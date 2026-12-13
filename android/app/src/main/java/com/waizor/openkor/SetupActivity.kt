package com.waizor.openkor

import android.content.Intent
import android.os.Bundle
import android.text.format.Formatter
import android.view.View
import android.view.WindowManager
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.google.android.material.button.MaterialButton
import com.google.android.material.progressindicator.LinearProgressIndicator
import kotlinx.coroutines.launch

/**
 * Launcher activity ensuring retail assets exist in app-private storage before starting
 * [OpenKorGameActivity]. Bypasses UI immediately when valid assets are already present.
 */
class SetupActivity : AppCompatActivity() {
    private val viewModel: SetupViewModel by viewModels()

    private val openZipLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) {
                viewModel.startZipImport(uri)
            }
        }

    private val openTreeLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
            if (uri != null) {
                viewModel.startImport(uri)
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        if (!viewModel.isImportRunning()) {
            RetailGameStorage.cleanupStaleStaging(filesDir)
            if (RetailGameStorage.findExistingGameDir(filesDir, getExternalFilesDir(null)) != null) {
                launchGameAndFinish()
                return
            }
        }

        setContentView(R.layout.activity_setup)

        val progressBar = findViewById<LinearProgressIndicator>(R.id.setupProgress)
        val statusText = findViewById<TextView>(R.id.setupStatus)
        val pickZipButton = findViewById<MaterialButton>(R.id.pickZipButton)
        val pickFolderButton = findViewById<MaterialButton>(R.id.pickFolderButton)
        val cancelButton = findViewById<MaterialButton>(R.id.cancelImportButton)

        pickZipButton.setOnClickListener {
            openZipLauncher.launch(ZIP_MIME_TYPES)
        }
        pickFolderButton.setOnClickListener {
            openTreeLauncher.launch(null)
        }
        cancelButton.setOnClickListener {
            viewModel.cancelImport()
        }

        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                viewModel.state.collect { ui ->
                    when (ui) {
                        ImportUiState.Idle -> {
                            setKeepScreenOn(false)
                            progressBar.visibility = View.GONE
                            statusText.visibility = View.GONE
                            setPickerButtonsEnabled(pickZipButton, pickFolderButton, enabled = true)
                            cancelButton.visibility = View.GONE
                        }

                        is ImportUiState.Importing -> {
                            setKeepScreenOn(true)
                            updateProgressIndicator(progressBar, ui.progressPercent)
                            statusText.visibility = View.VISIBLE
                            val sizeStr =
                                Formatter.formatShortFileSize(this@SetupActivity, ui.copiedBytes)
                            statusText.text = if (ui.progressPercent != null) {
                                getString(
                                    R.string.setup_progress_percent_format,
                                    ui.progressPercent,
                                    ui.copiedFiles,
                                    sizeStr,
                                )
                            } else {
                                getString(R.string.setup_progress_format, ui.copiedFiles, sizeStr)
                            }
                            setPickerButtonsEnabled(pickZipButton, pickFolderButton, enabled = false)
                            cancelButton.visibility = View.VISIBLE
                        }

                        is ImportUiState.Error -> {
                            setKeepScreenOn(false)
                            progressBar.visibility = View.GONE
                            statusText.visibility = View.VISIBLE
                            statusText.text = ui.message
                            setPickerButtonsEnabled(pickZipButton, pickFolderButton, enabled = true)
                            cancelButton.visibility = View.GONE
                        }

                        ImportUiState.Ready -> {
                            setKeepScreenOn(false)
                            launchGameAndFinish()
                        }
                    }
                }
            }
        }
    }

    private fun setPickerButtonsEnabled(
        pickZipButton: MaterialButton,
        pickFolderButton: MaterialButton,
        enabled: Boolean,
    ) {
        val visibility = if (enabled) View.VISIBLE else View.GONE
        pickZipButton.isEnabled = enabled
        pickZipButton.visibility = visibility
        pickFolderButton.isEnabled = enabled
        pickFolderButton.visibility = visibility
    }

    private fun updateProgressIndicator(progressBar: LinearProgressIndicator, percent: Int?) {
        val wantIndeterminate = percent == null
        if (progressBar.isIndeterminate != wantIndeterminate) {
            if (progressBar.visibility == View.VISIBLE) {
                progressBar.visibility = View.INVISIBLE
            }
            progressBar.isIndeterminate = wantIndeterminate
        }
        if (percent != null) {
            progressBar.max = 100
            progressBar.setProgressCompat(percent.coerceIn(0, 100), false)
        }
        progressBar.visibility = View.VISIBLE
    }

    private fun setKeepScreenOn(enabled: Boolean) {
        if (enabled) {
            window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        } else {
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
    }

    private fun launchGameAndFinish() {
        val intent = Intent(this, OpenKorGameActivity::class.java)
        startActivity(intent)
        finish()
    }

    private companion object {
        val ZIP_MIME_TYPES = arrayOf(
            "application/zip",
            "application/x-zip-compressed",
            "application/x-zip",
            "multipart/x-zip",
            "application/octet-stream",
        )
    }
}
