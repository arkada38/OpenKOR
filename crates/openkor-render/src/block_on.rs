//! Minimal single-threaded future executor for synchronous `wgpu` initialization.

use std::future::Future;
use std::pin::pin;
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Wake, Waker};

struct Signal {
    notified: Mutex<bool>,
    cvar: Condvar,
}

impl Signal {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            notified: Mutex::new(false),
            cvar: Condvar::new(),
        })
    }

    fn wait(&self) {
        let mut notified = self
            .notified
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while !*notified {
            notified = self
                .cvar
                .wait(notified)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        *notified = false;
    }
}

impl Wake for Signal {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        let mut notified = self
            .notified
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *notified = true;
        self.cvar.notify_one();
    }
}

/// Polls a `Future` to completion on the current thread without lost wakeups.
pub(crate) fn block_on<F: Future>(future: F) -> F::Output {
    let signal = Signal::new();
    let waker = Waker::from(Arc::clone(&signal));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(future);

    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => signal.wait(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    struct ImmediateWakeOnce {
        done: bool,
    }

    impl Future for ImmediateWakeOnce {
        type Output = u32;

        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<u32> {
            if self.done {
                Poll::Ready(42)
            } else {
                self.done = true;
                // Wake synchronously before returning Pending to test lost-wakeup safety.
                cx.waker().wake_by_ref();
                Poll::Pending
            }
        }
    }

    struct BackgroundThreadFuture {
        ready: Arc<AtomicBool>,
        started: bool,
    }

    impl Future for BackgroundThreadFuture {
        type Output = &'static str;

        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            if self.ready.load(Ordering::Acquire) {
                return Poll::Ready("done");
            }
            if !self.started {
                self.started = true;
                let ready = Arc::clone(&self.ready);
                let waker = cx.waker().clone();
                thread::spawn(move || {
                    ready.store(true, Ordering::Release);
                    waker.wake();
                });
            }
            Poll::Pending
        }
    }

    #[test]
    fn block_on_handles_immediate_and_cross_thread_wakeups() {
        assert_eq!(block_on(async { 7u32 + 5 }), 12);
        assert_eq!(block_on(ImmediateWakeOnce { done: false }), 42);
        assert_eq!(
            block_on(BackgroundThreadFuture {
                ready: Arc::new(AtomicBool::new(false)),
                started: false,
            }),
            "done"
        );
    }
}
