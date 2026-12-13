package com.waizor.openkor

import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.view.KeyEvent
import android.view.WindowManager
import androidx.activity.OnBackPressedCallback
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.google.androidgamesdk.GameActivity
import com.google.androidgamesdk.gametextinput.State
import kotlin.system.exitProcess

/**
 * Native `GameActivity` host for `libopenkor_android.so`.
 *
 * Enforces immersive sticky landscape presentation, display cutout short-edges rendering,
 * screen wake-lock, and single-fire Predictive Back -> `KEYCODE_ESCAPE` forwarding so system
 * Back gestures pause gameplay or dismiss modal menus instead of terminating the activity.
 */
class OpenKorGameActivity : GameActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // Seed GameTextInput's native buffer synchronously before Rust polls `text_input_state()`,
        // preventing `android-activity 0.6.1` from passing a null `text_UTF8` pointer to
        // `std::slice::from_raw_parts` before the first IME event arrives.
        stateChanged(State("", 0, 0, -1, -1), false)

        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            window.attributes = window.attributes.apply {
                layoutInDisplayCutoutMode =
                    WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            }
        }
        applyImmersiveFullscreen()

        // Invoked for Predictive Back gestures (API 33+) or any unhandled Back press.
        // Hardware/3-button KEYCODE_BACK is already consumed by GameActivity -> winit directly,
        // so calling super.onKeyDown/onKeyUp here delivers a single Escape without double-firing.
        onBackPressedDispatcher.addCallback(
            this,
            object : OnBackPressedCallback(true) {
                override fun handleOnBackPressed() {
                    val now = SystemClock.uptimeMillis()
                    super@OpenKorGameActivity.onKeyDown(
                        KeyEvent.KEYCODE_ESCAPE,
                        KeyEvent(now, now, KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_ESCAPE, 0),
                    )
                    super@OpenKorGameActivity.onKeyUp(
                        KeyEvent.KEYCODE_ESCAPE,
                        KeyEvent(now, now, KeyEvent.ACTION_UP, KeyEvent.KEYCODE_ESCAPE, 0),
                    )
                }
            },
        )
    }

    override fun onDestroy() {
        super.onDestroy()
        if (isFinishing) {
            // winit 0.30 forbids creating a second EventLoop in the same OS process; exit cleanly
            // after GameActivity finishes so the next launch starts in a fresh process.
            exitProcess(0)
        }
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) {
            applyImmersiveFullscreen()
        }
    }

    private fun applyImmersiveFullscreen() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        val controller = WindowInsetsControllerCompat(window, window.decorView)
        controller.systemBarsBehavior =
            WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        controller.hide(WindowInsetsCompat.Type.systemBars())
    }
}
