// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! This is the only file in this crate that knows that `cpal` exists.
//! `cpal` is a low-level layer for the input and output of the system, not a decoder.
//! So the use of `cpal` does not break the rule of the crate for format parsing, "build it, don't bind it" (see `crate::wav`, `crate::vorbis`).
//! This file opens the default output device of the system and drives the device from a [`Mixer`].
//! This file also continues to mix when there is no device to drive, so that the engine is where it would be when there is a device again.
//!
//! Two threads do this work, and neither of them is the thread of the device:
//!
//! - The first thread opens the stream of the device, keeps the stream, and closes the stream when it is told to.
//!   The system opens the stream, and the system can take a long time to do it.
//!   A sound server can hold a stream back for ever, until there is something to play the stream to.
//!   So no other thread waits for this thread.
//! - The second thread holds the mixer whenever no stream has the mixer.
//!   The second thread mixes with the mixer at the pace of the clock, into nothing: sounds start, continue and end, and nobody hears them.
//!   The second thread gives the mixer to a stream when that stream is open.
//!   The second thread takes the mixer back when the stream breaks or stops asking for sound, and then has another stream opened.
//!
//! The callback of a stream takes the mixer from a queue on which nobody waits (see `crate::spsc`), and plays silence until the callback has the mixer.
//! So there is still no lock that the callback has to wait on (see `crate::mixer`).
//!
//! The tests check all of that with something else in the place of the device.
//! The setup of the device and of the driver can only be verified by running a program on a machine that has a sound card, not by a test harness.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use crate::mixer::Mixer;
use crate::spsc;
use crate::warning;

/// The time that the default output device has to open before the engine continues without the device, for the moment.
/// This time is much longer than the time that a device takes to open when the device is there.
/// This time is shorter than the time that a program can wait for sound that the program can do without.
pub const OPEN_WITHIN: Duration = Duration::from_secs(5);

/// The rate at which an engine mixes when no device gave another rate at the start of the engine.
pub const NOMINAL_SAMPLE_RATE: u32 = 48_000;

/// The time before the engine looks again for a device that was not there, the first time.
/// The time is twice as long each time after that, up to [`SELDOM`] times as long.
/// (To look for a device is not free, and on some systems it is not silent.
/// When there is no device for hours, the engine does not look for a device every two seconds for hours.)
const AGAIN: Duration = Duration::from_secs(2);

/// The time that the engine waits before it looks for a device again is at most this many times longer than the first time.
const SELDOM: u32 = 16;

/// The time that a stream can stay without asking for sound.
/// After this time, the engine considers that the stream has stopped for good, closes the stream, and opens another stream.
const STALLED: Duration = Duration::from_secs(3);

/// How often the thread that holds the mixer mixes, when nothing else mixes.
const PACE: Duration = Duration::from_millis(10);

/// The number of frames that are mixed at one time when no device says how many.
const BLOCK_FRAMES: usize = 512;

/// The time that a stream takes to rise from silence to what the mixer mixes, after the stream gets the mixer.
/// The stream can take up sounds that started a long time before, and a start in the middle of a sound makes a click.
const RISE_SECONDS: f64 = 0.02;

/// The result of the first search for a device, when the engine started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Found {
    /// There is a device, and the device plays.
    Device,
    /// There is no device, or the device cannot be configured, or this crate does not know how to fill the sample format of the device.
    None,
    /// The device did not open within the time that it was given.
    Late,
}

/// What a stream uses to tell the code that opened the stream what is wrong: the stream is of no use any more.
pub type Broke = Box<dyn Fn() + Send>;

/// The output of an engine.
/// The output is the device that plays the [`Mixer`] of the engine when there is a device, and the mixing that continues unheard when there is no device.
/// Both continue while this value is kept alive, and both stop when this value is dropped.
pub struct AudioOutput {
    sample_rate: u32,
    found: Found,
    playing: Arc<AtomicBool>,
    tell: Sender<Told>,
    holder: Option<JoinHandle<()>>,
}

impl AudioOutput {
    /// The rate at which the mixer mixes.
    /// This is the rate of the device that was there when the engine started, or [`NOMINAL_SAMPLE_RATE`].
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The result of the first search for a device.
    pub fn found(&self) -> Found {
        self.found
    }

    /// Whether a device is playing the mixer at this moment.
    pub fn is_playing(&self) -> bool {
        self.playing.load(Ordering::Relaxed)
    }
}

impl Drop for AudioOutput {
    fn drop(&mut self) {
        // The stream is closed when this function returns, if the system closes the stream quickly enough.
        let _ = self.tell.send(Told::Stop);
        if let Some(holder) = self.holder.take() {
            let _ = holder.join();
        }
    }
}

/// What a stream plays.
/// The stream plays the mixer from the moment the mixer is handed over until the stream is closed.
/// Before that moment, the stream plays silence.
pub struct Played {
    mixer: Option<Box<Mixer>>,
    given: spsc::Receiver<Box<Mixer>>,
    back: spsc::Sender<Box<Mixer>>,
    /// The rate at which the mixer mixes, once that rate is decided.
    sample_rate: Option<u32>,
    /// The converter that changes that rate into the rate of a device that plays at another rate.
    converter: Option<Converter>,
    /// Counts how many times the stream has asked for sound.
    asked: Arc<AtomicU64>,
    /// The number of frames of the mixer that the stream has played, while the stream rises.
    risen: u32,
}

impl Played {
    /// Says how the stream of this value plays, before the stream plays.
    /// If the rate of the stream is not the rate at which the mixer mixes, the converter from one rate to the other is prepared here, where there is time to do it.
    pub fn plays_at(&mut self, channels: u16, sample_rate: u32) {
        self.converter = self
            .sample_rate
            .filter(|&mixed_at| mixed_at != sample_rate && sample_rate > 0 && channels > 0)
            .map(|mixed_at| Converter::new(channels, mixed_at, sample_rate));
    }

    /// Fills `out` with the sound that comes next, for a device with that number of channels at that rate.
    /// This is all that the callback of a stream does.
    pub fn fill(&mut self, out: &mut [f32], channels: u16, sample_rate: u32) {
        self.asked.fetch_add(1, Ordering::Relaxed);
        if self.mixer.is_none() {
            self.mixer = self.given.pop();
        }
        match (self.mixer.as_mut(), self.converter.as_mut()) {
            (Some(mixer), None) => mixer.fill_buffer(out, channels, sample_rate),
            (Some(mixer), Some(converter)) => converter.fill(mixer, out),
            (None, _) => {
                out.fill(0.0);
                return;
            }
        }
        // The stream rises from silence to that sound during its first moments.
        let rise = (f64::from(sample_rate) * RISE_SECONDS) as u32;
        if self.risen < rise && channels > 0 {
            for frame in out.chunks_mut(usize::from(channels)) {
                if self.risen >= rise {
                    break;
                }
                let gain = self.risen as f32 / rise as f32;
                frame.iter_mut().for_each(|sample| *sample *= gain);
                self.risen += 1;
            }
        }
    }
}

impl Drop for Played {
    fn drop(&mut self) {
        // The mixer goes back to the one that handed it over, whether the stream took the mixer or not.
        if let Some(mixer) = self.mixer.take().or_else(|| self.given.pop()) {
            let _ = self.back.push(mixer);
        }
    }
}

/// Converts what a mixer mixes at one rate into what a device plays at another rate.
/// Each frame of the device is on the smooth curve through the four frames of the mixer around it.
/// A voice whose pitch was changed is read in the same way (see `crate::mixer`).
///
/// The converter is for a device that cannot open at the rate at which the engine mixes.
/// Such a device appears after the engine has decided its rate, and plays at no other rate than its own.
/// The result is exact for anything that moves slowly, and a little dull and a little dirty at the very top of the spectrum.
struct Converter {
    channels: usize,
    mixed_at: u32,
    /// The distance that the frames of the mixer move for one frame of the device.
    step: f64,
    /// Four frames of the mixer in a row.
    /// The next frame of the device is between the second frame and the third frame.
    around: Vec<f32>,
    /// How far the next frame of the device is between those two frames, from 0 to 1.
    along: f64,
    /// The block that the mixer mixed in advance, and the number of frames of the block that are already taken.
    block: Vec<f32>,
    taken: usize,
}

impl Converter {
    fn new(channels: u16, mixed_at: u32, played_at: u32) -> Self {
        let channels = usize::from(channels);
        Self {
            channels,
            mixed_at,
            step: f64::from(mixed_at) / f64::from(played_at),
            around: vec![0.0; 4 * channels],
            along: 0.0,
            block: vec![0.0; BLOCK_FRAMES * channels],
            // Nothing is mixed yet.
            // When the first frame is taken, the mixer mixes a block.
            taken: BLOCK_FRAMES,
        }
    }

    fn fill(&mut self, mixer: &mut Mixer, out: &mut [f32]) {
        let channels = self.channels;
        let mut frames = out.chunks_exact_mut(channels);
        for frame in &mut frames {
            while self.along >= 1.0 {
                self.next(mixer);
                self.along -= 1.0;
            }
            let along = self.along as f32;
            for (channel, sample) in frame.iter_mut().enumerate() {
                let at = |frame: usize| self.around[frame * channels + channel];
                let (p0, p1, p2, p3) = (at(0), at(1), at(2), at(3));
                let c1 = 0.5 * (p2 - p0);
                let c2 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
                let c3 = 0.5 * (p3 - p0) + 1.5 * (p1 - p2);
                *sample = ((c3 * along + c2) * along + c1) * along + p1;
            }
            self.along += self.step;
        }
        frames.into_remainder().fill(0.0);
    }

    /// Moves forward by one frame of the mixer.
    fn next(&mut self, mixer: &mut Mixer) {
        let channels = self.channels;
        if self.taken == BLOCK_FRAMES {
            mixer.fill_buffer(&mut self.block, channels as u16, self.mixed_at);
            self.taken = 0;
        }
        self.around.copy_within(channels.., 0);
        let from = self.taken * channels;
        self.around[3 * channels..].copy_from_slice(&self.block[from..from + channels]);
        self.taken += 1;
    }
}

/// The messages that the thread that holds the mixer receives.
enum Told {
    /// From the thread that keeps the stream: the stream that was asked for is open, and plays at that rate.
    Opened { sample_rate: u32 },
    /// From the same thread: the stream could not be opened.
    NotOpened,
    /// From the same thread: the stream is closed, and what the stream played is back.
    Closed,
    /// From a stream, the one whose opening has that number: the stream is of no use any more.
    Broken { opening: u64 },
    /// From the engine: the engine is ending.
    Stop,
}

/// The requests that the thread that keeps the stream receives.
enum Ask {
    /// A request to open a stream.
    /// The stream plays the given value, at the given rate if the device can open at that rate.
    /// The stream says through `broke` when the stream is of no use any more.
    Open {
        played: Played,
        want: Option<u32>,
        broke: Broke,
    },
    /// A request to close the stream that is open.
    Close,
}

/// Opens the default output device and starts to play `mixer` to the device.
/// The mixing continues unheard whenever there is no device.
/// The function waits no longer than [`OPEN_WITHIN`] to say the result of the first search for a device.
/// Audio is good to have, but audio must not prevent the rest of the program from running, and must not delay it.
/// Returns nothing if no threads are available to do this work.
pub fn start(mixer: Mixer) -> Option<AudioOutput> {
    start_with(mixer, open, OPEN_WITHIN, AGAIN, STALLED)
}

/// Does the same as [`start`], but uses `open` to open a stream.
/// `open` receives what to play, the wanted rate if there is one, and what to say a break through.
/// `open` returns the stream and the rate at which the stream plays, or nothing.
/// Before `open` returns, `open` tells that rate to what the stream plays (see [`Played::plays_at`]).
/// `open` is called on its own thread, and that thread keeps the stream.
pub fn start_with<S: 'static>(
    mixer: Mixer,
    open: impl FnMut(Played, Option<u32>, Broke) -> Option<(S, u32)> + Send + 'static,
    within: Duration,
    again: Duration,
    stalled: Duration,
) -> Option<AudioOutput> {
    let (tell, told) = mpsc::channel();
    let (ask, asked) = mpsc::channel();
    let keeper = thread::Builder::new()
        .name("arioso-device".to_owned())
        .spawn({
            let tell = tell.clone();
            move || keep(open, &asked, &tell)
        })
        .ok()?;
    let playing = Arc::new(AtomicBool::new(false));
    let (first, found) = mpsc::channel();
    let holder = Holder {
        mixer: Some(Box::new(mixer)),
        sample_rate: None,
        lent: None,
        state: State::Waiting {
            until: Instant::now(),
        },
        openings: 0,
        ask,
        tell: tell.clone(),
        told,
        playing: playing.clone(),
        first: Some(first),
        started: Instant::now(),
        within,
        again,
        patience: again,
        stalled,
        keeper: Some(keeper),
        unheard: None,
        scratch: vec![0.0; BLOCK_FRAMES * 2],
    };
    let holder = thread::Builder::new()
        .name("arioso-output".to_owned())
        .spawn(move || holder.run())
        .ok()?;
    // The result is said within the given time, whatever the device does.
    let (sample_rate, found) = found.recv().ok()?;
    Some(AudioOutput {
        sample_rate,
        found,
        playing,
        tell,
        holder: Some(holder),
    })
}

/// Keeps the stream.
/// Opens a stream with `open` when it is asked to.
/// Closes the stream when it is asked to, or when nobody is left to ask.
fn keep<S>(
    mut open: impl FnMut(Played, Option<u32>, Broke) -> Option<(S, u32)>,
    asked: &Receiver<Ask>,
    tell: &Sender<Told>,
) {
    let mut stream = None;
    while let Ok(ask) = asked.recv() {
        let done = match ask {
            Ask::Open {
                played,
                want,
                broke,
            } => {
                drop(stream.take());
                // This call can take as long as the system wants.
                match open(played, want, broke) {
                    Some((opened, sample_rate)) => {
                        stream = Some(opened);
                        Told::Opened { sample_rate }
                    }
                    None => Told::NotOpened,
                }
            }
            Ask::Close => {
                drop(stream.take());
                Told::Closed
            }
        };
        if tell.send(done).is_err() {
            return;
        }
    }
}

/// The ends of the two queues of a stream: the stream takes the mixer from one queue and gives the mixer back through the other queue.
/// Also the value that tells whether the stream still asks for sound.
struct Lent {
    give: spsc::Sender<Box<Mixer>>,
    back: spsc::Receiver<Box<Mixer>>,
    /// Whether the stream was told the rate at which the mixer mixes.
    /// If the stream was told, the stream converts to its own rate when it has to.
    told_the_rate: bool,
    asked: Arc<AtomicU64>,
    /// The number of times the stream had asked for sound when it was last checked, and the moment when the stream last asked for more.
    seen: u64,
    alive_at: Instant,
}

/// The state of the thread that holds the mixer, in relation to the device.
#[derive(Debug, Clone, Copy, PartialEq)]
enum State {
    /// A stream is being opened.
    Opening,
    /// A stream is open, and the stream has the mixer.
    Playing,
    /// The stream is being closed.
    Closing,
    /// There is no stream.
    /// The thread asks for a stream at `until`.
    Waiting { until: Instant },
}

/// The thread that holds the mixer whenever no stream has the mixer.
struct Holder {
    mixer: Option<Box<Mixer>>,
    /// The rate at which the mixer mixes, once that rate is decided.
    /// After that, the rate never changes.
    sample_rate: Option<u32>,
    lent: Option<Lent>,
    state: State,
    /// The number of streams that were asked for.
    openings: u64,
    ask: Sender<Ask>,
    tell: Sender<Told>,
    told: Receiver<Told>,
    playing: Arc<AtomicBool>,
    /// The place to say the result of the first search for a device, until the result is said.
    first: Option<Sender<(u32, Found)>>,
    started: Instant,
    within: Duration,
    again: Duration,
    /// The time to wait, the next time a device is not there, before the thread looks for a device again.
    patience: Duration,
    stalled: Duration,
    keeper: Option<JoinHandle<()>>,
    /// The moment since which the mixer mixes unheard, and the number of frames that the mixer mixed since that moment.
    unheard: Option<(Instant, u64)>,
    scratch: Vec<f32>,
}

impl Holder {
    fn run(mut self) {
        loop {
            let now = Instant::now();
            if matches!(self.state, State::Waiting { until } if now >= until) {
                self.open();
            }
            // The engine waited long enough for the first device.
            // The engine continues without the device, and uses the device when the device comes.
            if self.first.is_some() && now.duration_since(self.started) >= self.within {
                self.settle(NOMINAL_SAMPLE_RATE, Found::Late);
            }
            self.watch(now);
            self.mix_unheard(now);

            let nap = if self.state == State::Playing {
                self.stalled / 4
            } else {
                PACE
            };
            let told = match self.told.recv_timeout(nap.min(self.within)) {
                Ok(told) => told,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => break,
            };
            match (told, self.state) {
                (Told::Stop, _) => break,
                (Told::Opened { sample_rate }, State::Opening) => self.opened(sample_rate),
                (Told::NotOpened, State::Opening) => {
                    self.lent = None;
                    self.settle(NOMINAL_SAMPLE_RATE, Found::None);
                    self.state = State::Waiting {
                        until: Instant::now() + self.patience,
                    };
                    self.patience = (self.patience * 2).min(self.again * SELDOM);
                }
                (Told::Broken { opening }, State::Playing) if opening == self.openings => {
                    warning::warn(format_args!(
                        "the audio output device is lost; going on unheard until there is one \
                         again"
                    ));
                    self.close();
                }
                (Told::Closed, State::Closing) => self.closed(),
                // A message about a stream that is gone, or a message that comes out of order.
                _ => {}
            }
        }
        self.end();
    }

    /// Says the result of the first search for a device, and the rate at which the mixer mixes from now on, if they were not said yet.
    fn settle(&mut self, sample_rate: u32, found: Found) {
        let sample_rate = *self.sample_rate.get_or_insert(sample_rate);
        if let Some(first) = self.first.take() {
            let _ = first.send((sample_rate, found));
        }
    }

    /// Asks for a stream, to give the mixer to that stream.
    fn open(&mut self) {
        if self.mixer.is_none() {
            return;
        }
        let (give, given) = spsc::channel(1);
        let (back, returned) = spsc::channel(1);
        let asked = Arc::new(AtomicU64::new(0));
        let played = Played {
            mixer: None,
            given,
            back,
            sample_rate: self.sample_rate,
            converter: None,
            asked: asked.clone(),
            risen: 0,
        };
        self.openings += 1;
        let (tell, opening) = (self.tell.clone(), self.openings);
        let broke: Broke = Box::new(move || {
            let _ = tell.send(Told::Broken { opening });
        });
        self.lent = Some(Lent {
            give,
            back: returned,
            told_the_rate: self.sample_rate.is_some(),
            asked,
            seen: 0,
            alive_at: Instant::now(),
        });
        let ask = Ask::Open {
            played,
            want: self.sample_rate,
            broke,
        };
        let _ = self.ask.send(ask);
        self.state = State::Opening;
    }

    /// A stream is open, at `sample_rate`.
    /// The stream is given the mixer.
    fn opened(&mut self, sample_rate: u32) {
        let late = self.first.is_none();
        // The first stream that opens decides the rate at which the mixer mixes.
        let mixed_at = *self.sample_rate.get_or_insert(sample_rate);
        // The stream was opened before the rate of the mixer was decided, and at another rate.
        // The stream was not told to convert, so the stream is opened again and is then told to convert.
        let told_the_rate = self.lent.as_ref().is_some_and(|lent| lent.told_the_rate);
        if sample_rate != mixed_at && !told_the_rate {
            self.close();
            return;
        }
        let (Some(mixer), Some(lent)) = (self.mixer.take(), self.lent.as_mut()) else {
            self.close();
            return;
        };
        if let Err(mixer) = lent.give.push(mixer) {
            // There is no room in a queue in which nothing was put.
            // This cannot happen in practice.
            self.mixer = Some(mixer);
            self.close();
            return;
        }
        lent.seen = lent.asked.load(Ordering::Relaxed);
        lent.alive_at = Instant::now();
        self.unheard = None;
        self.patience = self.again;
        self.state = State::Playing;
        self.playing.store(true, Ordering::Relaxed);
        // The result is said only when the device plays.
        // So whoever receives the result finds that the device really plays.
        self.settle(sample_rate, Found::Device);
        if late {
            if sample_rate == mixed_at {
                warning::warn(format_args!(
                    "the audio output device is open; heard from here on"
                ));
            } else {
                warning::warn(format_args!(
                    "the audio output device is open, at {sample_rate} Hz where the engine \
                     mixes at {mixed_at} Hz; heard from here on, converted"
                ));
            }
        }
    }

    /// Checks whether the stream that plays still asks for sound.
    /// A stream that has not asked for some time has stopped for good, without saying anything.
    fn watch(&mut self, now: Instant) {
        if self.state != State::Playing {
            return;
        }
        let Some(lent) = self.lent.as_mut() else {
            return;
        };
        let asked = lent.asked.load(Ordering::Relaxed);
        if asked != lent.seen {
            lent.seen = asked;
            lent.alive_at = now;
        } else if now.duration_since(lent.alive_at) >= self.stalled {
            warning::warn(format_args!(
                "the audio output device has stopped asking for sound; going on unheard \
                 until there is one again"
            ));
            self.close();
        }
    }

    /// Asks for the stream to be closed.
    fn close(&mut self) {
        self.playing.store(false, Ordering::Relaxed);
        let _ = self.ask.send(Ask::Close);
        self.state = State::Closing;
    }

    /// The stream is closed.
    /// The mixer is back, and the thread asks for another stream soon.
    fn closed(&mut self) {
        if self.mixer.is_none() {
            self.mixer = self.lent.as_mut().and_then(|lent| lent.back.pop());
        }
        self.lent = None;
        self.state = State::Waiting {
            until: Instant::now() + self.again / 4,
        };
    }

    /// Mixes what is due, into nothing, while no stream has the mixer.
    /// The mixing follows the pace of the clock, as if a device asked for the sound.
    fn mix_unheard(&mut self, now: Instant) {
        let (Some(mixer), Some(sample_rate)) = (self.mixer.as_mut(), self.sample_rate) else {
            return;
        };
        let (since, mixed) = self.unheard.get_or_insert((now, 0));
        let due = (now.duration_since(*since).as_secs_f64() * f64::from(sample_rate)) as u64;
        let mut owed = due.saturating_sub(*mixed);
        // The thread was delayed.
        // The thread does not mix what is too late to mix.
        if owed > u64::from(sample_rate) / 4 {
            self.unheard = Some((now, 0));
            return;
        }
        *mixed += owed;
        while owed > 0 {
            let frames = owed.min(BLOCK_FRAMES as u64) as usize;
            mixer.fill_buffer(&mut self.scratch[..frames * 2], 2, sample_rate);
            owed -= frames as u64;
        }
    }

    /// The engine is ending.
    /// The thread that keeps the stream is released, and that thread closes the stream because nobody is left to ask it anything.
    fn end(self) {
        self.playing.store(false, Ordering::Relaxed);
        // A thread that is opening a stream can stay in that work for ever.
        // Nobody waits for that thread, and that thread ends when its work is done and finds nobody to tell.
        // A thread in any other state is closing the stream, or is about to close the stream.
        // In that case, the stream is closed when the engine is gone.
        let stuck = self.state == State::Opening;
        let Holder { ask, keeper, .. } = self;
        drop(ask);
        if let Some(keeper) = keeper.filter(|_| !stuck) {
            let _ = keeper.join();
        }
    }
}

/// Opens the default output device and starts the device playing `played`, at the wanted rate if the device can open at that rate.
/// Returns the stream and the rate at which the stream plays.
/// Returns nothing if no output device is available, if the device cannot be configured, or if this crate does not know how to fill the sample format of the device.
fn open(mut played: Played, want: Option<u32>, broke: Broke) -> Option<(cpal::Stream, u32)> {
    let host = cpal::default_host();
    let device = host.default_output_device()?;
    let default = device.default_output_config().ok()?;
    // Open the device at the rate at which the mixer mixes, when the device can open at that rate.
    // Then nothing stands between the mixer and the device.
    let supported_config = want
        .filter(|&rate| rate != default.sample_rate())
        .and_then(|rate| at_rate(&device, &default, rate))
        .unwrap_or(default);
    let sample_format = supported_config.sample_format();
    let config: cpal::StreamConfig = supported_config.into();
    let channels = config.channels;
    let sample_rate = config.sample_rate;

    if sample_format != cpal::SampleFormat::F32 {
        // The warning is said only once, because the device is looked for again and again.
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            warning::warn(format_args!(
                "unsupported audio output sample format: {sample_format:?}"
            ));
        }
        return None;
    }

    let err_fn = move |err: cpal::Error| {
        warning::warn(format_args!("audio output stream error: {err}"));
        // These are the errors that a stream does not recover from.
        // The stream is closed, and another stream is opened.
        // The stream recovers from the other errors: a buffer that came too late, a route that changed while the stream played.
        if matches!(
            err.kind(),
            cpal::ErrorKind::DeviceNotAvailable
                | cpal::ErrorKind::StreamInvalidated
                | cpal::ErrorKind::HostUnavailable
        ) {
            broke();
        }
    };

    played.plays_at(channels, sample_rate);
    let stream = device
        .build_output_stream(
            config,
            move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                played.fill(data, channels, sample_rate)
            },
            err_fn,
            None,
        )
        .ok()?;

    stream.play().ok()?;
    Some((stream, sample_rate))
}

/// The way to make `device` play at `sample_rate`, with the channels and the sample format that the device has by default, if there is such a way.
fn at_rate(
    device: &cpal::Device,
    default: &cpal::SupportedStreamConfig,
    sample_rate: u32,
) -> Option<cpal::SupportedStreamConfig> {
    device
        .supported_output_configs()
        .ok()?
        .filter(|range| {
            range.channels() == default.channels()
                && range.sample_format() == default.sample_format()
        })
        .find_map(|range| range.try_with_sample_rate(sample_rate))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AudioEngine, BusId, Clip, Delay, VoicePosition};
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;

    /// What the tests use in the place of the system and its devices.
    struct System {
        /// The rate at which the device that is there plays by default, if there is a device.
        device: Mutex<Option<u32>>,
        /// Whether that device can open at another rate than its own rate.
        at_any_rate: AtomicBool,
        /// Whether the system holds back the streams that are opened.
        held_back: AtomicBool,
        /// Whether the streams that are open ask for sound.
        asking: AtomicBool,
        /// The rate that was wanted for each stream, in the order in which the streams were asked for.
        /// Also the number of streams that were opened, and the number of streams that are open.
        wanted: Mutex<Vec<Option<u32>>>,
        opened: AtomicUsize,
        open: AtomicUsize,
        /// What says that each stream is broken, in the order in which the streams opened.
        broke: Mutex<Vec<Broke>>,
        /// The left side of what the streams were given to play.
        heard: Mutex<Vec<f32>>,
    }

    impl System {
        fn with(device: Option<u32>) -> Arc<Self> {
            Arc::new(Self {
                device: Mutex::new(device),
                at_any_rate: AtomicBool::new(true),
                held_back: AtomicBool::new(false),
                asking: AtomicBool::new(true),
                wanted: Mutex::default(),
                opened: AtomicUsize::new(0),
                open: AtomicUsize::new(0),
                broke: Mutex::default(),
                heard: Mutex::default(),
            })
        }

        fn plug(&self, device: Option<u32>) {
            *self.device.lock().unwrap() = device;
        }

        fn opened(&self) -> usize {
            self.opened.load(Ordering::SeqCst)
        }

        fn open(&self) -> usize {
            self.open.load(Ordering::SeqCst)
        }

        fn wanted(&self) -> Vec<Option<u32>> {
            self.wanted.lock().unwrap().clone()
        }

        /// Makes the stream that opened at that place say that it is broken.
        fn break_stream(&self, place: usize) {
            (self.broke.lock().unwrap()[place])();
        }

        /// The amount of sound that was heard until now.
        fn mark(&self) -> usize {
            self.heard.lock().unwrap().len()
        }

        /// The sound that was heard since `mark`.
        fn heard_since(&self, mark: usize) -> Vec<f32> {
            self.heard.lock().unwrap()[mark..].to_vec()
        }

        /// The size of the largest step from one heard frame to the next frame, since `mark`.
        /// If `mark` is the start, the first step is counted from silence.
        fn steepest_since(&self, mark: usize) -> f32 {
            let heard = self.heard_since(mark.saturating_sub(1));
            let from_silence = if mark == 0 {
                heard.first().copied()
            } else {
                None
            };
            heard
                .windows(2)
                .map(|pair| (pair[1] - pair[0]).abs())
                .chain(from_silence.map(f32::abs))
                .fold(0.0, f32::max)
        }

        /// Waits until `level` is heard since `mark`, with a tolerance of one hundredth.
        fn wait_to_hear(&self, mark: usize, level: f32) {
            wait_for("the level to be heard", || {
                self.heard_since(mark)
                    .iter()
                    .any(|sample| (sample - level).abs() < 0.01)
            });
        }
    }

    /// A stream for the tests.
    /// This stream is a thread that asks for sound as a device does, and keeps what it is given.
    struct Stream {
        system: Arc<System>,
        stop: Arc<AtomicBool>,
        asking: Option<JoinHandle<()>>,
    }

    impl Drop for Stream {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(asking) = self.asking.take() {
                asking.join().unwrap();
            }
            self.system.open.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// What opens a stream on `system`, as [`open`] does on the real system.
    fn opener(
        system: Arc<System>,
    ) -> impl FnMut(Played, Option<u32>, Broke) -> Option<(Stream, u32)> + Send + 'static {
        move |mut played, want, broke| {
            system.wanted.lock().unwrap().push(want);
            while system.held_back.load(Ordering::SeqCst) {
                thread::sleep(Duration::from_millis(5));
            }
            let own = (*system.device.lock().unwrap())?;
            let sample_rate = want
                .filter(|_| system.at_any_rate.load(Ordering::SeqCst))
                .unwrap_or(own);
            played.plays_at(2, sample_rate);
            system.broke.lock().unwrap().push(broke);
            system.opened.fetch_add(1, Ordering::SeqCst);
            system.open.fetch_add(1, Ordering::SeqCst);
            let stop = Arc::new(AtomicBool::new(false));
            let asking = thread::spawn({
                let (system, stop) = (system.clone(), stop.clone());
                move || {
                    // Each buffer holds two thousandths of a second.
                    let mut buffer = vec![0.0; 2 * (sample_rate as usize / 500)];
                    while !stop.load(Ordering::SeqCst) {
                        if system.asking.load(Ordering::SeqCst) {
                            played.fill(&mut buffer, 2, sample_rate);
                            let left = buffer.chunks_exact(2).map(|frame| frame[0]);
                            system.heard.lock().unwrap().extend(left);
                        }
                        thread::sleep(Duration::from_millis(2));
                    }
                }
            });
            let stream = Stream {
                system: system.clone(),
                stop,
                asking: Some(asking),
            };
            Some((stream, sample_rate))
        }
    }

    /// An engine that `system` plays.
    /// The engine waits `within` for its first device, and looks for a device again every tenth of a second.
    /// The engine gives up on a device that has not asked for sound for three tenths of a second.
    fn engine(system: &Arc<System>, within: Duration) -> AudioEngine {
        let open = opener(system.clone());
        AudioEngine::played_by(move |mixer| {
            start_with(
                mixer,
                open,
                within,
                Duration::from_millis(100),
                Duration::from_millis(300),
            )
        })
    }

    /// Waits until `there` says yes.
    /// Panics if `there` has not said yes within ten seconds.
    fn wait_for(what: &str, there: impl Fn() -> bool) {
        let started = Instant::now();
        while !there() {
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "waited ten seconds for {what}"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }

    /// A sound of `seconds` seconds at the same level from start to end, at `sample_rate`.
    fn level(level: f32, seconds: f32, sample_rate: u32) -> Arc<Clip> {
        Arc::new(Clip {
            samples: vec![level; (seconds * sample_rate as f32) as usize],
            sample_rate,
            channels: 1,
        })
    }

    /// Plays a level that continues, and a level that is over after a tenth of a second.
    fn play_one_that_lasts_and_one_that_ends(engine: &AudioEngine, sample_rate: u32) {
        engine.play_looping(level(0.5, 0.5, sample_rate), VoicePosition::Fixed, 1.0);
        engine.play_one_shot(level(0.1, 0.1, sample_rate), VoicePosition::Fixed, 1.0);
        assert_eq!(engine.active_voice_count(), 2);
    }

    #[test]
    fn a_device_that_is_there_plays_the_engine_at_its_own_rate() {
        let system = System::with(Some(44_100));
        let engine = engine(&system, OPEN_WITHIN);
        assert!(engine.has_output_device());
        assert_eq!(engine.device_sample_rate(), Some(44_100));
        // The device is asked for as it is, and the engine takes its rate from the device.
        assert_eq!(system.wanted(), [None]);
        assert_eq!((system.opened(), system.open()), (1, 1));

        engine.play_looping(level(0.5, 0.5, 44_100), VoicePosition::Fixed, 1.0);
        system.wait_to_hear(0, 0.5);

        // The stream is closed when the engine is gone, not some time after.
        drop(engine);
        assert_eq!((system.opened(), system.open()), (1, 0));
    }

    #[test]
    fn with_no_device_the_engine_goes_on_unheard_and_is_heard_when_one_turns_up() {
        let system = System::with(None);
        let started = Instant::now();
        let engine = engine(&system, OPEN_WITHIN);
        assert!(started.elapsed() < Duration::from_secs(2));
        assert!(!engine.has_output_device());
        assert_eq!(engine.device_sample_rate(), Some(NOMINAL_SAMPLE_RATE));

        // A sound that plays goes on at the pace of the clock.
        // A sound that lasts one second is not over after a third of a second.
        // The sound is over in the end, whether it is heard or not.
        engine.play_looping(level(0.5, 0.5, 48_000), VoicePosition::Fixed, 1.0);
        engine.play_one_shot(level(0.1, 1.0, 48_000), VoicePosition::Fixed, 1.0);
        let played = Instant::now();
        thread::sleep(Duration::from_millis(300));
        assert_eq!(engine.active_voice_count(), 2);
        wait_for("the short one to end", || engine.active_voice_count() == 1);
        let lasted = played.elapsed();
        assert!(lasted >= Duration::from_millis(900), "{lasted:?}");
        assert!(lasted < Duration::from_secs(3), "{lasted:?}");
        assert!(!engine.has_output_device());
        assert_eq!(system.opened(), 0);
        // The engine looks for the device again and again, at the rate at which the engine mixes.
        // The engine looks after one tenth of a second, then after two tenths, then after four tenths.
        wait_for("it to be looked for again", || system.wanted().len() >= 4);
        let looked = started.elapsed();
        assert!(looked >= Duration::from_millis(700), "{looked:?}");
        assert_eq!(system.wanted()[..3], [None, Some(48_000), Some(48_000)]);

        system.plug(Some(44_100));
        wait_for("the device to play", || engine.has_output_device());
        // The sound that continued unheard is now heard.
        // The device plays at the rate of the engine, not at its own rate.
        system.wait_to_hear(0, 0.5);
        assert_eq!((system.opened(), system.open()), (1, 1));
        assert_eq!(engine.device_sample_rate(), Some(48_000));
        assert_eq!(engine.active_voice_count(), 1);
        // The stream takes up the sound in the middle, and rises to the sound.
        // The rise is half of full scale over 960 frames, with no sudden step up to the sound.
        let steepest = system.steepest_since(0);
        assert!(steepest < 0.5 / 900.0, "{steepest}");
    }

    #[test]
    fn a_device_that_breaks_is_let_go_of_and_the_next_one_taken_up() {
        let system = System::with(Some(44_100));
        let engine = engine(&system, OPEN_WITHIN);
        engine.play_looping(level(0.5, 0.5, 44_100), VoicePosition::Fixed, 1.0);
        system.wait_to_hear(0, 0.5);

        // The device is unplugged.
        // The stream says so, and the stream is closed.
        system.plug(None);
        system.break_stream(0);
        wait_for("the stream to be closed", || system.open() == 0);
        assert!(!engine.has_output_device());
        // The engine continues with the mixer that it had.
        // A sound that must end does end.
        engine.play_one_shot(level(0.1, 0.1, 44_100), VoicePosition::Fixed, 1.0);
        assert_eq!(engine.active_voice_count(), 2);
        wait_for("the short one to end", || engine.active_voice_count() == 1);

        // Another device comes, with another rate.
        // The device is opened at the rate of the engine.
        system.plug(Some(48_000));
        wait_for("the next device to play", || engine.has_output_device());
        let mark = system.mark();
        system.wait_to_hear(mark, 0.5);
        assert_eq!((system.opened(), system.open()), (2, 1));
        assert_eq!(system.wanted().last(), Some(&Some(44_100)));
        assert_eq!(engine.device_sample_rate(), Some(44_100));

        // What the stream that is gone says now has no effect on the stream that plays.
        system.break_stream(0);
        thread::sleep(Duration::from_millis(300));
        assert!(engine.has_output_device());
        assert_eq!((system.opened(), system.open()), (2, 1));
    }

    #[test]
    fn a_device_that_stops_asking_for_sound_is_closed_and_another_opened() {
        let system = System::with(Some(48_000));
        let engine = engine(&system, OPEN_WITHIN);
        engine.play_looping(level(0.5, 0.5, 48_000), VoicePosition::Fixed, 1.0);
        system.wait_to_hear(0, 0.5);
        // A stream that is asked for sound is left alone, for any length of time.
        thread::sleep(Duration::from_millis(600));
        assert_eq!(system.opened(), 1);
        assert!(engine.has_output_device());

        system.asking.store(false, Ordering::SeqCst);
        wait_for("the stream to be closed", || system.open() == 0);
        assert!(!engine.has_output_device());
        // The engine has its mixer back, and continues.
        engine.play_one_shot(level(0.1, 0.1, 48_000), VoicePosition::Fixed, 1.0);
        wait_for("the short one to end", || engine.active_voice_count() == 1);

        system.asking.store(true, Ordering::SeqCst);
        let mark = system.mark();
        system.wait_to_hear(mark, 0.5);
        wait_for("the next stream to play", || engine.has_output_device());
        assert!(system.opened() >= 2);
    }

    #[test]
    fn a_device_held_back_is_not_waited_for_and_is_taken_up_when_it_opens() {
        let system = System::with(Some(48_000));
        system.held_back.store(true, Ordering::SeqCst);
        let started = Instant::now();
        let engine = engine(&system, Duration::from_millis(150));
        let waited = started.elapsed();
        assert!(waited >= Duration::from_millis(150), "{waited:?}");
        assert!(waited < Duration::from_secs(2), "{waited:?}");
        assert!(!engine.has_output_device());
        assert_eq!(engine.device_sample_rate(), Some(NOMINAL_SAMPLE_RATE));

        // During this time the engine continues, unheard.
        play_one_that_lasts_and_one_that_ends(&engine, 48_000);
        wait_for("the short one to end", || engine.active_voice_count() == 1);
        assert_eq!((system.opened(), system.wanted().len()), (0, 1));

        system.held_back.store(false, Ordering::SeqCst);
        wait_for("the device to play", || engine.has_output_device());
        system.wait_to_hear(0, 0.5);
        assert_eq!((system.opened(), system.open()), (1, 1));
    }

    #[test]
    fn a_late_device_of_another_rate_is_opened_again_to_be_converted_to() {
        let system = System::with(Some(44_100));
        system.at_any_rate.store(false, Ordering::SeqCst);
        system.held_back.store(true, Ordering::SeqCst);
        let engine = engine(&system, Duration::from_millis(100));
        assert_eq!(engine.device_sample_rate(), Some(NOMINAL_SAMPLE_RATE));
        engine.play_looping(level(0.5, 0.5, 48_000), VoicePosition::Fixed, 1.0);

        // The stream opens as it was asked for at a time when there was no rate to ask for.
        // That is not good enough, so the stream is asked for again.
        system.held_back.store(false, Ordering::SeqCst);
        wait_for("the device to play", || engine.has_output_device());
        assert_eq!(system.wanted(), [None, Some(48_000)]);
        assert_eq!((system.opened(), system.open()), (2, 1));
        // A level is the same level at any rate.
        system.wait_to_hear(0, 0.5);
        wait_for("a tenth of a second of it", || system.mark() >= 4410);
        let heard = system.heard_since(0);
        let (least, most) = heard
            .iter()
            .fold((0.0f32, 0.0f32), |(least, most), sample| {
                (least.min(*sample), most.max(*sample))
            });
        assert!(least > -0.001 && most < 0.501, "{least} to {most}");
        assert!(
            heard[heard.len() - 441..]
                .iter()
                .all(|sample| *sample == 0.5)
        );
        // The stream rises to the level over 882 frames, with almost no sudden step up to the level.
        // The very first frames have nothing before them to be converted from, and they come three frames late.
        let steepest = system.steepest_since(0);
        assert!(steepest < 0.5 / 250.0, "{steepest}");
    }

    #[test]
    fn what_is_mixed_at_one_rate_is_played_at_another_at_the_pitch_it_has() {
        let system = System::with(None);
        let engine = engine(&system, OPEN_WITHIN);
        assert_eq!(engine.device_sample_rate(), Some(48_000));
        // 480 Hz: one period is a hundred frames, at 48 000 Hz.
        let tone = Clip {
            samples: (0..4800)
                .map(|n| 0.5 * (n as f32 * std::f32::consts::TAU / 100.0).sin())
                .collect(),
            sample_rate: 48_000,
            channels: 1,
        };
        engine.play_looping(Arc::new(tone), VoicePosition::Fixed, 1.0);

        // A device that plays at 44 100 Hz and at no other rate.
        system.at_any_rate.store(false, Ordering::SeqCst);
        system.plug(Some(44_100));
        wait_for("the device to play", || engine.has_output_device());
        wait_for("half a second of it", || system.mark() >= 44_100);
        let heard = system.heard_since(system.mark() - 22_050);
        // The tone crosses zero twice 480 times in one second.
        // This is half of a second, so there are 480 crossings.
        // A count of 441 would mean that the tone is played as it was mixed, a tone and a half too low.
        let crossings = heard
            .windows(2)
            .filter(|pair| (pair[0] < 0.0) != (pair[1] < 0.0))
            .count();
        assert!((476..=484).contains(&crossings), "{crossings}");
        let loudest = heard
            .iter()
            .fold(0.0f32, |most, sample| most.max(sample.abs()));
        assert!((0.49..0.51).contains(&loudest), "{loudest}");
        // The sound is still a tone.
        // The sound is nowhere steeper than a tone of that pitch and that height is at its steepest point.
        let steepest = heard
            .windows(2)
            .map(|pair| (pair[1] - pair[0]).abs())
            .fold(0.0, f32::max);
        let of_the_tone = 0.5 * std::f32::consts::TAU * 480.0 / 44_100.0;
        assert!(steepest < of_the_tone * 1.02, "{steepest}");
    }

    #[test]
    fn an_effect_keeps_its_time_on_a_device_of_another_rate() {
        let system = System::with(None);
        let engine = engine(&system, OPEN_WITHIN);
        // One echo, a tenth of a second after the sound, as loud as the sound.
        let echo = Delay {
            time: 0.1,
            feedback: 0.0,
            dry: 1.0,
            wet: 1.0,
        };
        engine.add_effect(BusId::MASTER, echo).unwrap();

        system.at_any_rate.store(false, Ordering::SeqCst);
        system.plug(Some(44_100));
        wait_for("the device to play", || engine.has_output_device());
        thread::sleep(Duration::from_millis(100));
        let mark = system.mark();
        engine.play_one_shot(level(0.8, 0.02, 48_000), VoicePosition::Fixed, 1.0);
        wait_for("the sound and its echo", || {
            system.mark() >= mark + 44_100 / 2
        });
        let heard = system.heard_since(mark);
        let loud = |sample: &f32| sample.abs() > 0.3;
        let sound = heard.iter().position(loud).expect("the sound");
        let after = sound + 2000;
        let echo = after + heard[after..].iter().position(loud).expect("its echo");
        // The distance is a tenth of a second in frames of the device.
        // A distance of 4800 would mean that the effect counts its own time in frames of the device.
        let between = echo - sound;
        assert!((4400..=4420).contains(&between), "{between}");
    }

    #[test]
    fn how_the_first_look_for_a_device_went_is_said() {
        let mixer = || crate::mixer::Mixer::new().0;
        let (again, stalled) = (Duration::from_millis(100), Duration::from_millis(300));

        let there = System::with(Some(96_000));
        let output = start_with(mixer(), opener(there), OPEN_WITHIN, again, stalled).unwrap();
        assert_eq!(output.found(), Found::Device);
        assert_eq!((output.sample_rate(), output.is_playing()), (96_000, true));

        let none = System::with(None);
        let output = start_with(mixer(), opener(none), OPEN_WITHIN, again, stalled).unwrap();
        assert_eq!(output.found(), Found::None);
        assert_eq!((output.sample_rate(), output.is_playing()), (48_000, false));

        let held_back = System::with(Some(96_000));
        held_back.held_back.store(true, Ordering::SeqCst);
        let within = Duration::from_millis(100);
        let output =
            start_with(mixer(), opener(held_back.clone()), within, again, stalled).unwrap();
        assert_eq!(output.found(), Found::Late);
        assert_eq!((output.sample_rate(), output.is_playing()), (48_000, false));
        // The first result is still the result that is said later.
        held_back.held_back.store(false, Ordering::SeqCst);
        wait_for("the device to play", || output.is_playing());
        assert_eq!(output.found(), Found::Late);
        assert_eq!(output.sample_rate(), 48_000);
    }

    #[test]
    fn an_engine_that_goes_while_its_device_is_held_back_does_not_wait_for_it() {
        let system = System::with(Some(48_000));
        system.held_back.store(true, Ordering::SeqCst);
        let engine = engine(&system, Duration::from_millis(100));
        let going = Instant::now();
        drop(engine);
        assert!(going.elapsed() < Duration::from_secs(1));
        // The stream opens in the end.
        // There is nobody to play, so the stream is closed at once.
        system.held_back.store(false, Ordering::SeqCst);
        wait_for("the stream to open and close", || {
            (system.opened(), system.open()) == (1, 0)
        });
    }

    #[test]
    fn a_device_that_cannot_be_opened_without_a_panic_leaves_the_engine_unheard() {
        let failing = |_: Played, _: Option<u32>, _: Broke| -> Option<((), u32)> {
            // This does not use `panic!`, because this failure is expected and says nothing.
            std::panic::resume_unwind(Box::new("the driver gave up"));
        };
        let engine = AudioEngine::played_by(move |mixer| {
            start_with(
                mixer,
                failing,
                Duration::from_millis(100),
                Duration::from_millis(100),
                Duration::from_millis(300),
            )
        });
        assert!(!engine.has_output_device());
        assert_eq!(engine.device_sample_rate(), Some(NOMINAL_SAMPLE_RATE));
        play_one_that_lasts_and_one_that_ends(&engine, 48_000);
        wait_for("the short one to end", || engine.active_voice_count() == 1);
    }

    #[test]
    fn how_long_a_device_is_given() {
        assert_eq!(OPEN_WITHIN, Duration::from_secs(5));
        assert_eq!(AGAIN, Duration::from_secs(2));
        assert_eq!(AGAIN * SELDOM, Duration::from_secs(32));
        assert_eq!(STALLED, Duration::from_secs(3));
        assert_eq!(NOMINAL_SAMPLE_RATE, 48_000);
    }
}
