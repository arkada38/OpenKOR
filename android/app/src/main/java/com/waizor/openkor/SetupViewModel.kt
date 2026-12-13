package com.waizor.openkor

import android.app.Application
import android.content.ContentResolver
import android.net.Uri
import android.provider.DocumentsContract
import android.provider.OpenableColumns
import android.text.format.Formatter
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import java.io.File
import java.io.IOException
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

sealed interface ImportUiState {
    data object Idle : ImportUiState

    data class Importing(
        val copiedFiles: Int,
        val copiedBytes: Long,
        val progressPercent: Int? = null,
    ) : ImportUiState

    data class Error(val message: String) : ImportUiState

    data object Ready : ImportUiState
}

/**
 * Rotation-safe [AndroidViewModel] executing one-time Storage Access Framework folder or `.zip`
 * archive imports into app-private `filesDir/game.importing`, followed by atomic promotion to
 * `filesDir/game`.
 */
class SetupViewModel(application: Application) : AndroidViewModel(application) {
    private val _state = MutableStateFlow<ImportUiState>(ImportUiState.Idle)
    val state: StateFlow<ImportUiState> = _state.asStateFlow()

    private var importJob: Job? = null

    fun isImportRunning(): Boolean = importJob?.isCompleted == false

    fun startImport(treeUri: Uri) = launchImport { app, internalDir, staging ->
        val resolver = app.contentResolver
        val rootDocId = DocumentsContract.getTreeDocumentId(treeUri)
        val rootEntries = resolveSafRetailRoot(resolver, treeUri, rootDocId)
            ?: throw MissingRetailMarkersException("Selected folder is missing TRUCK.INI or COMMON/")

        RetailGameStorage.cleanupStaleStaging(internalDir)
        if (!staging.mkdirs()) {
            throw IOException("Cannot create staging directory: ${staging.path}")
        }

        val progress = CopyProgress()
        val copyBuffer = ByteArray(RetailGameStorage.IO_BUFFER_SIZE)
        copyEntries(resolver, treeUri, rootEntries, staging, progress, copyBuffer)
        true
    }

    fun startZipImport(zipUri: Uri) = launchImport { app, internalDir, staging ->
        val resolver = app.contentResolver
        RetailGameStorage.cleanupStaleStaging(internalDir)

        val totalArchiveBytes = queryDocumentSize(resolver, zipUri)
        if (totalArchiveBytes != null) {
            val availableBytes = internalDir.usableSpace
            if (availableBytes < totalArchiveBytes) {
                val requiredStr = Formatter.formatShortFileSize(app, totalArchiveBytes)
                val availableStr = Formatter.formatShortFileSize(app, availableBytes)
                _state.value = ImportUiState.Error(
                    app.getString(
                        R.string.setup_error_insufficient_space,
                        requiredStr,
                        availableStr,
                    ),
                )
                return@launchImport false
            }
            _state.value = ImportUiState.Importing(
                copiedFiles = 0,
                copiedBytes = 0L,
                progressPercent = 0,
            )
        }

        val ctx = currentCoroutineContext()
        RetailGameStorage.extractZipWithFallback(
            openStream = {
                resolver.openInputStream(zipUri)
                    ?: throw IOException("Cannot read selected ZIP archive")
            },
            stagingDir = staging,
            totalArchiveBytes = totalArchiveBytes,
            checkCancelled = { ctx.ensureActive() },
            onProgress = { files, bytes, percent ->
                _state.value = ImportUiState.Importing(
                    copiedFiles = files,
                    copiedBytes = bytes,
                    progressPercent = percent,
                )
            },
        )
        true
    }

    private fun launchImport(
        stageBlock: suspend (app: Application, internalDir: File, staging: File) -> Boolean,
    ) {
        if (isImportRunning()) return
        val app = getApplication<Application>()
        val internalDir = app.filesDir
        val staging = RetailGameStorage.stagingDir(internalDir)

        importJob = viewModelScope.launch(Dispatchers.IO) {
            _state.value = ImportUiState.Importing(copiedFiles = 0, copiedBytes = 0L)
            try {
                if (stageBlock(app, internalDir, staging)) {
                    RetailGameStorage.promoteStagingDir(internalDir, staging)
                    _state.value = ImportUiState.Ready
                }
            } catch (cancelled: CancellationException) {
                RetailGameStorage.cleanupStaleStaging(internalDir)
                _state.value = ImportUiState.Idle
                throw cancelled
            } catch (_: InvalidZipArchiveException) {
                RetailGameStorage.cleanupStaleStaging(internalDir)
                _state.value = ImportUiState.Error(app.getString(R.string.setup_error_invalid_zip))
            } catch (_: MissingRetailMarkersException) {
                RetailGameStorage.cleanupStaleStaging(internalDir)
                _state.value =
                    ImportUiState.Error(app.getString(R.string.setup_error_missing_markers))
            } catch (t: Throwable) {
                RetailGameStorage.cleanupStaleStaging(internalDir)
                val reason = t.message?.takeIf { it.isNotBlank() } ?: t.javaClass.simpleName
                _state.value =
                    ImportUiState.Error(app.getString(R.string.setup_error_import_failed, reason))
            }
        }
    }

    fun cancelImport() {
        importJob?.cancel()
    }

    private data class SafChild(
        val docId: String,
        val name: String,
        val isDirectory: Boolean,
    )

    private class CopyProgress {
        var files: Int = 0
        var bytes: Long = 0L
        var lastReportedBytes: Long = 0L
    }

    private fun queryDocumentSize(resolver: ContentResolver, uri: Uri): Long? =
        runCatching {
            resolver.query(uri, arrayOf(OpenableColumns.SIZE), null, null, null)?.use { cursor ->
                val sizeIdx = cursor.getColumnIndex(OpenableColumns.SIZE)
                if (sizeIdx >= 0 && cursor.moveToFirst() && !cursor.isNull(sizeIdx)) {
                    cursor.getLong(sizeIdx).takeIf { it > 0L }
                } else {
                    null
                }
            }
        }.getOrNull()

    private suspend fun resolveSafRetailRoot(
        resolver: ContentResolver,
        treeUri: Uri,
        rootDocId: String,
    ): List<SafChild>? {
        var currentDocId = rootDocId
        for (depth in 0..RetailGameStorage.MAX_WRAPPER_UNWRAP_DEPTH) {
            val children = queryChildren(resolver, treeUri, currentDocId)
            val significant = children.filterNot { RetailGameStorage.isIgnorableMetadataName(it.name) }
            val hasTruckIni = significant.any {
                !it.isDirectory && it.name.equals("TRUCK.INI", ignoreCase = true)
            }
            val hasCommonDir = significant.any {
                it.isDirectory && it.name.equals("COMMON", ignoreCase = true)
            }
            if (hasTruckIni && hasCommonDir) {
                return significant
            }
            if (depth == RetailGameStorage.MAX_WRAPPER_UNWRAP_DEPTH) {
                return null
            }
            if (significant.size != 1 || !significant[0].isDirectory) {
                return null
            }
            currentDocId = significant[0].docId
        }
        return null
    }

    private suspend fun queryChildren(
        resolver: ContentResolver,
        treeUri: Uri,
        parentDocId: String,
    ): List<SafChild> {
        val childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, parentDocId)
        val projection = arrayOf(
            DocumentsContract.Document.COLUMN_DOCUMENT_ID,
            DocumentsContract.Document.COLUMN_DISPLAY_NAME,
            DocumentsContract.Document.COLUMN_MIME_TYPE,
        )
        val result = ArrayList<SafChild>()
        resolver.query(childrenUri, projection, null, null, null)?.use { cursor ->
            val idIdx = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
            val nameIdx = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_DISPLAY_NAME)
            val mimeIdx = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_MIME_TYPE)
            while (cursor.moveToNext()) {
                currentCoroutineContext().ensureActive()
                val docId = if (idIdx >= 0) cursor.getString(idIdx) else null
                val rawName = if (nameIdx >= 0) cursor.getString(nameIdx) else null
                val mime = if (mimeIdx >= 0) cursor.getString(mimeIdx) else null
                if (docId.isNullOrEmpty()) continue
                val safeName = RetailGameStorage.validateSafeChildName(rawName)
                val isDir = mime == DocumentsContract.Document.MIME_TYPE_DIR
                result.add(SafChild(docId = docId, name = safeName, isDirectory = isDir))
            }
        } ?: throw IOException("Unable to list SAF folder")
        return result
    }

    private suspend fun copyEntries(
        resolver: ContentResolver,
        treeUri: Uri,
        entries: List<SafChild>,
        destDir: File,
        progress: CopyProgress,
        buffer: ByteArray,
    ) {
        for (entry in entries) {
            currentCoroutineContext().ensureActive()
            if (RetailGameStorage.isIgnorableMetadataName(entry.name)) {
                continue
            }
            val target = RetailGameStorage.resolveSafeChild(destDir, entry.name)
            if (entry.isDirectory) {
                if (!target.exists() && !target.mkdirs()) {
                    throw IOException("Cannot create directory: ${target.path}")
                }
                val children = queryChildren(resolver, treeUri, entry.docId)
                copyEntries(resolver, treeUri, children, target, progress, buffer)
            } else {
                val docUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, entry.docId)
                resolver.openInputStream(docUri)?.use { input ->
                    target.outputStream().use { output ->
                        while (true) {
                            currentCoroutineContext().ensureActive()
                            val read = input.read(buffer)
                            if (read < 0) break
                            output.write(buffer, 0, read)
                            progress.bytes += read
                            if (progress.bytes - progress.lastReportedBytes >=
                                RetailGameStorage.PROGRESS_BYTE_INTERVAL
                            ) {
                                progress.lastReportedBytes = progress.bytes
                                _state.value = ImportUiState.Importing(
                                    copiedFiles = progress.files,
                                    copiedBytes = progress.bytes,
                                )
                            }
                        }
                    }
                } ?: throw IOException("Cannot read SAF file: ${entry.name}")
                progress.files += 1
                progress.lastReportedBytes = progress.bytes
                _state.value = ImportUiState.Importing(
                    copiedFiles = progress.files,
                    copiedBytes = progress.bytes,
                )
            }
        }
    }
}
