// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Clips that are converted to the sample rate of the output device before they are played.
//! Each clip is converted once, on the thread that plays the clip.
//! So the audio thread only has to copy the clips when it mixes them (see [`crate::resample`] for the cost of a conversion on the audio thread).
//!
//! A caller always gives the engine its own `Arc<Clip>`, at the rate at which the clip was loaded or generated, whatever this rate is.
//! The mixer receives the converted copy that this module makes.
//! This module makes the copy the first time the clip is played, or before that (see `AudioEngine::prepare_clip`).
//! This module finds the same copy again every time after that.
//! This module recognises a clip by its `Arc`, not by its contents.
//! So keep the `Arc` and clone it to play the clip, and do not build a new `Arc` for each play.
//!
//! A copy lives as long as the caller holds the clip that the copy was made from.
//! A copy also lives as long as a voice is still playing the copy.

use std::sync::{Arc, Mutex, Weak};

use crate::clip::Clip;
use crate::resample::{resample_clip, resample_region};

struct Entry {
    /// The clip as the caller holds it.
    /// The reference is weak, because this entry must not be the thing that keeps the clip alive.
    /// But while this entry holds the weak reference, the allocation that the reference points to cannot be given to another clip.
    /// For this reason, comparing pointers is a correct way to recognise the clip.
    source: Weak<Clip>,
    /// A loop and a one-shot are not converted in the same way (see [`resample_clip`]).
    /// So a clip that is played in both ways has two copies.
    /// For a loop, this is the first frame of the part that repeats, and the frame after its last frame.
    region: Option<(usize, usize)>,
    sample_rate: u32,
    prepared: Arc<Clip>,
    /// The same region in the copy.
    prepared_region: Option<(usize, usize)>,
}

#[derive(Default)]
pub struct PreparedClips {
    entries: Mutex<Vec<Entry>>,
}

impl PreparedClips {
    /// Returns `clip` in the form that the mixer must receive to play it at `sample_rate`.
    /// Returns `clip` itself when `clip` is already at that rate, or when `clip` has no rate to convert from.
    /// In the other cases, returns a converted copy.
    /// If this is the first time, the copy is made now, and this takes a time that is proportional to the length of the clip.
    /// `region` is the part that repeats, if the clip is played as a loop: its first frame, and the frame after its last frame.
    /// It holds at least one frame of `clip`, and nothing past the end of `clip`.
    /// Returns the place of this part in the returned clip too.
    pub fn get(
        &self,
        clip: &Arc<Clip>,
        region: Option<(usize, usize)>,
        sample_rate: u32,
    ) -> (Arc<Clip>, Option<(usize, usize)>) {
        if clip.sample_rate == sample_rate
            || clip.sample_rate == 0
            || sample_rate == 0
            || clip.frame_count() == 0
        {
            return (clip.clone(), region);
        }

        if let Ok(mut entries) = self.entries.lock() {
            // Remove the copies of clips that the caller no longer holds.
            entries.retain(|entry| entry.source.strong_count() > 0);
            let found = entries.iter().find(|entry| {
                std::ptr::eq(entry.source.as_ptr(), Arc::as_ptr(clip))
                    && entry.region == region
                    && entry.sample_rate == sample_rate
            });
            if let Some(entry) = found {
                return (entry.prepared.clone(), entry.prepared_region);
            }
        }

        // The conversion runs with the lock released.
        // The conversion can take some time, and the lookups of another thread have no reason to wait for it.
        // Two threads that play the same clip for the first time at the same moment can both convert the clip.
        // In that case the second copy is only an extra copy that is not needed.
        let (prepared, prepared_region) = match region {
            Some((start, end)) if (start, end) != (0, clip.frame_count()) => {
                let (prepared, region) = resample_region(clip, sample_rate, start, end);
                (prepared, Some(region))
            }
            _ => {
                let prepared = resample_clip(clip, sample_rate, region.is_some());
                let whole = region.map(|_| (0, prepared.frame_count()));
                (prepared, whole)
            }
        };
        let prepared = Arc::new(prepared);
        if let Ok(mut entries) = self.entries.lock() {
            entries.push(Entry {
                source: Arc::downgrade(clip),
                region,
                sample_rate,
                prepared: prepared.clone(),
                prepared_region,
            });
        }
        (prepared, prepared_region)
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.lock().unwrap().len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns the copy of a clip that is played one time, or as a loop of the whole clip.
    fn get(
        prepared: &PreparedClips,
        clip: &Arc<Clip>,
        looping: bool,
        sample_rate: u32,
    ) -> Arc<Clip> {
        let region = looping.then(|| (0, clip.frame_count()));
        prepared.get(clip, region, sample_rate).0
    }
    use crate::bus::BusId;
    use crate::mixer::{AudioCommand, TestMixer, VoiceId, VoicePosition};

    /// One tenth of a second of a 10 kHz tone at 44.1 kHz.
    fn tone() -> Arc<Clip> {
        let samples = (0..4410)
            .map(|n| (std::f64::consts::TAU * 10_000.0 * n as f64 / 44_100.0).sin() as f32)
            .collect();
        Arc::new(Clip {
            samples,
            sample_rate: 44_100,
            channels: 1,
        })
    }

    #[test]
    fn a_clip_already_at_the_rate_is_handed_back_itself() {
        let prepared = PreparedClips::default();
        let clip = tone();
        assert!(Arc::ptr_eq(&get(&prepared, &clip, false, 44_100), &clip));
        assert_eq!(prepared.len(), 0);
    }

    #[test]
    fn a_clip_with_nothing_to_convert_is_handed_back_itself() {
        let prepared = PreparedClips::default();
        let no_rate = Arc::new(Clip {
            samples: vec![0.5; 8],
            sample_rate: 0,
            channels: 1,
        });
        let empty = Arc::new(Clip {
            samples: Vec::new(),
            sample_rate: 44_100,
            channels: 1,
        });
        assert!(Arc::ptr_eq(
            &get(&prepared, &no_rate, false, 48_000),
            &no_rate
        ));
        assert!(Arc::ptr_eq(&get(&prepared, &empty, false, 48_000), &empty));
        let clip = tone();
        assert!(Arc::ptr_eq(&get(&prepared, &clip, false, 0), &clip));
        assert_eq!(prepared.len(), 0);
    }

    #[test]
    fn a_clip_is_converted_once_and_found_again() {
        let prepared = PreparedClips::default();
        let clip = tone();
        let first = get(&prepared, &clip, false, 48_000);
        assert_eq!(first.sample_rate, 48_000);
        assert_eq!(first.frame_count(), 4800);
        // The second call uses another handle on the same clip, as a caller does when it clones its `Arc` to play the clip.
        let second = get(&prepared, &clip.clone(), false, 48_000);
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(prepared.len(), 1);
    }

    #[test]
    fn two_clips_alike_are_still_two_clips() {
        let prepared = PreparedClips::default();
        let (a, b) = (tone(), tone());
        assert!(!Arc::ptr_eq(
            &get(&prepared, &a, false, 48_000),
            &get(&prepared, &b, false, 48_000)
        ));
        assert_eq!(prepared.len(), 2);
    }

    #[test]
    fn a_loop_and_a_one_shot_of_the_same_clip_are_converted_apart() {
        let prepared = PreparedClips::default();
        let clip = tone();
        let one_shot = get(&prepared, &clip, false, 48_000);
        let looped = get(&prepared, &clip, true, 48_000);
        assert!(!Arc::ptr_eq(&one_shot, &looped));
        assert_eq!(prepared.len(), 2);
    }

    #[test]
    fn a_copy_goes_when_the_clip_it_was_made_from_does() {
        let prepared = PreparedClips::default();
        let (kept, dropped) = (tone(), tone());
        get(&prepared, &kept, false, 48_000);
        let copy = Arc::downgrade(&get(&prepared, &dropped, false, 48_000));
        assert_eq!(prepared.len(), 2);

        drop(dropped);
        // The next lookup notices that the clip is gone, whatever clip the lookup is for.
        get(&prepared, &kept, false, 48_000);
        assert_eq!(prepared.len(), 1);
        assert!(copy.upgrade().is_none(), "the copy's samples are freed");
    }

    /// Plays `clip` once on a 48 kHz mixer.
    /// Returns the left channel of `frames` frames.
    fn played_at_48k(clip: Arc<Clip>, looping: bool, frames: usize) -> Vec<f32> {
        let mut mixer = TestMixer::new();
        mixer.queue(AudioCommand::Play {
            id: VoiceId::new(),
            clip,
            position: VoicePosition::Fixed,
            looping,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: crate::voices::Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        let mut out = vec![0.0; frames * 2];
        mixer.fill_buffer(&mut out, 2, 48_000);
        out.chunks(2).map(|frame| frame[0]).collect()
    }

    #[test]
    fn a_prepared_one_shot_sounds_as_the_mixer_would_have_made_it() {
        // This test compares two ways to play the same clip.
        // In the first way, the clip is converted before it is played, and the mixer only copies it.
        // In the second way, the mixer converts the clip while it plays.
        // Both ways must give the same samples, except for rounding, and the same silence after the end.
        let clip = tone();
        let prepared = get(&PreparedClips::default(), &clip, false, 48_000);
        let live = played_at_48k(clip, false, 5000);
        let ahead = played_at_48k(prepared, false, 5000);
        for (n, (a, b)) in ahead.iter().zip(&live).enumerate() {
            assert!((a - b).abs() < 1e-5, "frame {n}: {a} ahead, {b} live");
        }
        assert!(live[100..4700].iter().any(|&s| s.abs() > 0.9));
        assert!(ahead[4800..].iter().all(|&s| s == 0.0));
    }

    #[test]
    fn a_prepared_loop_sounds_as_the_mixer_would_have_made_it() {
        // 4410 frames at 44.1 kHz are exactly 4800 frames at 48 kHz.
        // So the loop is not stretched, and the two ways must agree on every lap of the loop.
        let clip = tone();
        let prepared = get(&PreparedClips::default(), &clip, true, 48_000);
        let live = played_at_48k(clip, true, 12_000);
        let ahead = played_at_48k(prepared, true, 12_000);
        for (n, (a, b)) in ahead.iter().zip(&live).enumerate() {
            assert!((a - b).abs() < 1e-5, "frame {n}: {a} ahead, {b} live");
        }
    }
}
