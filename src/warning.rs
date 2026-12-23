// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The engine has some things to say that no return value can carry.
//! Examples: there is no output device, the file of a stream is found to be damaged in the middle, the device reported an error.
//! These things are not a reason for any part of the program to fail, because sound is useful but not necessary.
//! But somebody wants to know about these things when there is no sound.
//!
//! The warnings go to the standard error stream, unless the program has said where it wants the warnings (see [`set_warning_handler`]).
//! This crate does this with a few lines of its own code, in place of a logging crate.
//!
//! The engine never sends a warning from the callback of the device, because the callback has no time for it (see `crate::mixer`).
//! The warnings come from the threads that call the engine, from the threads that decode streams, and from the thread on which the system reports the errors of a device.

use std::fmt;
use std::sync::{Arc, PoisonError, RwLock};

type Handler = Arc<dyn Fn(&str) + Send + Sync>;

/// The place where warnings go.
/// `None` means the standard error stream.
static HANDLER: RwLock<Option<Handler>> = RwLock::new(None);

/// From now on, gives every warning of this crate to `handler`, and no longer writes the warning to the standard error stream.
/// The program can use this to send the warning to its own log, to show the warning on the screen, or to drop the warning.
///
/// ```
/// // Send the warnings to the log of the game, with the other messages.
/// arioso::set_warning_handler(|warning| println!("[audio] {warning}"));
/// ```
///
/// The handler belongs to the whole program, not to one engine.
/// Any thread can call the handler, except the callback of the audio device.
pub fn set_warning_handler(handler: impl Fn(&str) + Send + Sync + 'static) {
    let mut held = HANDLER.write().unwrap_or_else(PoisonError::into_inner);
    *held = Some(Arc::new(handler));
}

/// Sends `message` to the place where warnings go.
pub(crate) fn warn(message: fmt::Arguments<'_>) {
    // Take the handler out of the lock before calling the handler.
    // A handler can take a long time, and a handler can set another handler.
    let handler = HANDLER
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    match handler {
        Some(handler) => handler(&message.to_string()),
        None => eprintln!("arioso: {message}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn a_warning_goes_to_the_handler_the_program_has_set() {
        // All the tests of the crate share the handler.
        // So this handler keeps only the warnings that are for this test.
        static HEARD: Mutex<Vec<String>> = Mutex::new(Vec::new());
        warn(format_args!(
            "to the standard error stream, for want of a handler"
        ));
        set_warning_handler(|warning| {
            if warning.starts_with("for the test:") {
                HEARD.lock().unwrap().push(warning.to_owned());
            }
        });
        warn(format_args!("for the test: {} of {}", 1, 2));
        std::thread::spawn(|| warn(format_args!("for the test: from another thread")))
            .join()
            .unwrap();
        assert_eq!(
            *HEARD.lock().unwrap(),
            ["for the test: 1 of 2", "for the test: from another thread"]
        );

        // A handler can set another handler, and the handler does not block when it does this.
        set_warning_handler(|warning| {
            if warning == "for the test: change" {
                set_warning_handler(|_| {});
            }
        });
        warn(format_args!("for the test: change"));
        warn(format_args!("for the test: to nobody"));
        assert_eq!(HEARD.lock().unwrap().len(), 2);
    }
}
