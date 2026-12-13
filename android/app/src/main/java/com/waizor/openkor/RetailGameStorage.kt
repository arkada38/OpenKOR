package com.waizor.openkor

import java.io.BufferedInputStream
import java.io.File
import java.io.FilterInputStream
import java.io.IOException
import java.io.InputStream
import java.nio.charset.CharacterCodingException
import java.nio.charset.Charset
import java.nio.charset.StandardCharsets
import java.util.zip.ZipException
import java.util.zip.ZipInputStream

/**
 * Thrown when `ZipInputStream.nextEntry` fails to decode a non-UTF-8 entry filename under the
 * active charset so callers can distinguish charset fallback retries from path-safety rejections.
 */
class ZipEntryCharsetException(cause: Throwable) :
    IOException("ZIP archive contains filenames incompatible with the active charset", cause)

/**
 * Thrown when an input stream contains zero ZIP entries (empty file or non-ZIP data).
 */
class InvalidZipArchiveException(message: String) : IOException(message)

/**
 * Thrown when a staged retail directory does not contain `TRUCK.INI` and `COMMON/`.
 */
class MissingRetailMarkersException(message: String) : IOException(message)

/**
 * [FilterInputStream] counting raw bytes consumed from an underlying stream (used beneath
 * [BufferedInputStream] to report compressed ZIP progress).
 */
class CountingInputStream(delegate: InputStream) : FilterInputStream(delegate) {
    @Volatile
    var bytesRead: Long = 0L
        private set

    override fun read(): Int {
        val value = `in`.read()
        if (value >= 0) {
            bytesRead += 1L
        }
        return value
    }

    override fun read(b: ByteArray, off: Int, len: Int): Int {
        val count = `in`.read(b, off, len)
        if (count > 0) {
            bytesRead += count.toLong()
        }
        return count
    }

    override fun skip(n: Long): Long {
        val skipped = `in`.skip(n)
        if (skipped > 0) {
            bytesRead += skipped
        }
        return skipped
    }
}

/**
 * Pure JVM storage helpers shared between [SetupActivity], [SetupViewModel], and unit tests.
 *
 * Precedence and marker validation mirror `crates/openkor-android/src/lib.rs`:
 * `<internalFilesDir>/game` is preferred over `<externalFilesDir>/game` (`adb push` shortcut),
 * and a directory is valid only when both `TRUCK.INI` (file) and `COMMON` (directory) exist
 * case-insensitively.
 */
object RetailGameStorage {
    const val GAME_DIR_NAME = "game"
    const val STAGING_DIR_NAME = "game.importing"
    const val MAX_WRAPPER_UNWRAP_DEPTH = 2
    const val DEFAULT_MAX_EXTRACTED_BYTES = 4L * 1024L * 1024L * 1024L
    const val IO_BUFFER_SIZE = 64 * 1024
    const val PROGRESS_BYTE_INTERVAL = 256L * 1024L

    fun gameDir(baseDir: File): File = File(baseDir, GAME_DIR_NAME)

    fun stagingDir(internalFilesDir: File): File = File(internalFilesDir, STAGING_DIR_NAME)

    fun isIgnorableMetadataName(name: String): Boolean =
        name.equals("__MACOSX", ignoreCase = true) ||
            name.equals(".DS_Store", ignoreCase = true) ||
            name.equals("Thumbs.db", ignoreCase = true) ||
            name.startsWith("._")

    fun isIgnorableMetadataPath(segments: List<String>): Boolean =
        segments.any { it.equals("__MACOSX", ignoreCase = true) } ||
            (segments.isNotEmpty() && isIgnorableMetadataName(segments.last()))

    fun isValidRetailGameDir(dir: File?): Boolean {
        if (dir == null || !dir.isDirectory) return false
        val children = dir.listFiles() ?: return false
        var hasTruckIni = false
        var hasCommonDir = false
        for (child in children) {
            if (child.name.equals("TRUCK.INI", ignoreCase = true) && child.isFile) {
                hasTruckIni = true
            } else if (child.name.equals("COMMON", ignoreCase = true) && child.isDirectory) {
                hasCommonDir = true
            }
        }
        return hasTruckIni && hasCommonDir
    }

    /**
     * Resolves the retail root directory inside [rootDir], automatically descending up to
     * [maxDepth] single-directory wrapper levels while ignoring OS metadata entries.
     */
    fun resolveRetailRoot(rootDir: File?, maxDepth: Int = MAX_WRAPPER_UNWRAP_DEPTH): File? {
        var current = rootDir ?: return null
        if (!current.isDirectory) return null
        for (depth in 0..maxDepth) {
            if (isValidRetailGameDir(current)) {
                return current
            }
            if (depth == maxDepth) {
                return null
            }
            val significantChildren =
                current.listFiles()?.filterNot { isIgnorableMetadataName(it.name) } ?: return null
            if (significantChildren.size != 1 || !significantChildren[0].isDirectory) {
                return null
            }
            current = significantChildren[0]
        }
        return null
    }

    fun findExistingGameDir(internalFilesDir: File, externalFilesDir: File?): File? {
        val internalCandidate = gameDir(internalFilesDir)
        if (isValidRetailGameDir(internalCandidate)) {
            return internalCandidate
        }
        val externalCandidate = externalFilesDir?.let { gameDir(it) }
        if (isValidRetailGameDir(externalCandidate)) {
            return externalCandidate
        }
        return null
    }

    fun cleanupStaleStaging(internalFilesDir: File) {
        val staging = stagingDir(internalFilesDir)
        if (staging.exists()) {
            staging.deleteRecursively()
        }
    }

    /**
     * Validates an untrusted SAF `COLUMN_DISPLAY_NAME` or path segment against traversal attacks.
     */
    fun validateSafeChildName(rawName: String?): String {
        val name = rawName?.trim()
        require(!name.isNullOrEmpty()) { "Entry has blank display name" }
        require(name != "." && name != "..") { "Unsafe relative entry name: $name" }
        require(!name.contains('/') && !name.contains('\\') && !name.contains('\u0000')) {
            "Unsafe path separator in entry name: $name"
        }
        return name
    }

    fun resolveSafeChild(parentDir: File, rawChildName: String?): File {
        val safeName = validateSafeChildName(rawChildName)
        val parentCanonical = parentDir.canonicalFile
        val child = File(parentCanonical, safeName)
        val childCanonical = child.canonicalFile
        val prefix = parentCanonical.path.trimEnd(File.separatorChar) + File.separatorChar
        if (!childCanonical.path.startsWith(prefix)) {
            throw SecurityException("Entry escapes destination directory: $safeName")
        }
        return childCanonical
    }

    /**
     * Returns the ordered ZIP filename charsets: UTF-8 first, then PKZIP OEM `IBM866` (or
     * `windows-1251` if `IBM866` is unsupported on the runtime).
     */
    fun zipFallbackCharsets(): List<Charset> {
        // shortcut: prefers PKZIP-standard IBM866 over heuristic CP1251 detection, upgrade only if users report CP1251-encoded Cyrillic save names inside ZIPs
        val result = mutableListOf(StandardCharsets.UTF_8)
        when {
            Charset.isSupported("IBM866") -> result.add(Charset.forName("IBM866"))
            Charset.isSupported("windows-1251") -> result.add(Charset.forName("windows-1251"))
        }
        return result
    }

    /**
     * Normalizes a raw ZIP entry path (`\` -> `/`), rejects absolute paths, Windows drive prefixes,
     * empty interior segments, and traversal segments (`..`), and strips benign `.` segments.
     */
    fun parseSafeZipEntrySegments(rawEntryName: String): List<String> {
        require(rawEntryName.isNotBlank()) { "ZIP entry has blank name" }
        val normalized = rawEntryName.replace('\\', '/')
        require(!normalized.startsWith("/")) { "Absolute path in ZIP entry: $rawEntryName" }
        val trimmed = normalized.trimEnd('/')
        val rawSegments = trimmed.split('/')
        val safeSegments = ArrayList<String>(rawSegments.size)
        for (segment in rawSegments) {
            require(segment.isNotEmpty()) { "Empty path segment in ZIP entry: $rawEntryName" }
            if (segment == ".") {
                continue
            }
            safeSegments.add(validateSafeChildName(segment))
        }
        require(safeSegments.isEmpty() || !safeSegments[0].contains(':')) {
            "Drive-prefixed path in ZIP entry: $rawEntryName"
        }
        return safeSegments
    }

    /**
     * Streams a ZIP archive into [stagingDir] using [charset], validating all entry paths,
     * skipping OS metadata, rejecting file/directory collisions and Zip Bombs, and emitting
     * throttled progress updates.
     */
    @Throws(IOException::class)
    fun extractZipStream(
        inputStream: InputStream,
        stagingDir: File,
        charset: Charset,
        totalArchiveBytes: Long? = null,
        maxExtractedBytes: Long = DEFAULT_MAX_EXTRACTED_BYTES,
        checkCancelled: () -> Unit = {},
        onProgress: (extractedFiles: Int, extractedBytes: Long, progressPercent: Int?) -> Unit =
            { _, _, _ -> },
    ) {
        val stagingCanonical = stagingDir.canonicalFile
        val stagingPrefix = stagingCanonical.path.trimEnd(File.separatorChar) + File.separatorChar
        val counting = CountingInputStream(inputStream)
        val buffered = BufferedInputStream(counting, IO_BUFFER_SIZE)
        val buffer = ByteArray(IO_BUFFER_SIZE)
        var entriesSeen = 0
        var extractedFiles = 0
        var extractedBytes = 0L
        var totalDecompressedBytes = 0L
        var lastReportedBytes = 0L

        fun accountDecompressed(read: Int) {
            totalDecompressedBytes += read.toLong()
            if (totalDecompressedBytes > maxExtractedBytes) {
                throw IOException("ZIP archive exceeds maximum allowed extracted size")
            }
        }

        fun drainEntryBounded(zis: ZipInputStream) {
            while (true) {
                checkCancelled()
                val read = zis.read(buffer)
                if (read < 0) break
                accountDecompressed(read)
            }
        }

        fun computePercent(): Int? =
            totalArchiveBytes?.takeIf { it > 0L }?.let { total ->
                ((counting.bytesRead * 100L) / total).toInt().coerceIn(0, 100)
            }

        fun ensureContained(candidate: File, rawName: String): File {
            val canonical = candidate.canonicalFile
            if (!canonical.path.startsWith(stagingPrefix)) {
                throw SecurityException("ZIP entry escapes staging directory: $rawName")
            }
            return canonical
        }

        fun ensureDirectory(dir: File, rawName: String) {
            ensureContained(dir, rawName)
            if (dir.exists()) {
                if (!dir.isDirectory) {
                    throw IOException("Path collision: file exists where directory required: $rawName")
                }
            } else if (!dir.mkdir()) {
                throw IOException("Cannot create directory: ${dir.path}")
            }
        }

        fun isCharsetDecodeFailure(error: Throwable): Boolean =
            generateSequence(error) { it.cause }.any {
                it is IllegalArgumentException || it is CharacterCodingException
            }

        ZipInputStream(buffered, charset).use { zis ->
            while (true) {
                checkCancelled()
                val entry = try {
                    zis.nextEntry
                } catch (e: IllegalArgumentException) {
                    throw ZipEntryCharsetException(e)
                } catch (e: ZipException) {
                    if (isCharsetDecodeFailure(e)) {
                        throw ZipEntryCharsetException(e)
                    }
                    throw e
                } ?: break

                entriesSeen += 1
                val rawName = entry.name
                val normalized = rawName.replace('\\', '/')
                val isDir = entry.isDirectory || normalized.endsWith("/")
                val segments = parseSafeZipEntrySegments(rawName)
                if (segments.isEmpty() || isIgnorableMetadataPath(segments)) {
                    drainEntryBounded(zis)
                    zis.closeEntry()
                    continue
                }

                var currentDir = stagingCanonical
                for (i in 0 until segments.size - 1) {
                    currentDir = File(currentDir, segments[i])
                    ensureDirectory(currentDir, rawName)
                }
                val target = ensureContained(File(currentDir, segments.last()), rawName)

                if (isDir) {
                    ensureDirectory(target, rawName)
                    drainEntryBounded(zis)
                } else {
                    if (target.isDirectory) {
                        throw IOException("Path collision: directory exists at file entry: $rawName")
                    }
                    target.outputStream().use { output ->
                        while (true) {
                            checkCancelled()
                            val read = zis.read(buffer)
                            if (read < 0) break
                            accountDecompressed(read)
                            extractedBytes += read.toLong()
                            output.write(buffer, 0, read)
                            if (extractedBytes - lastReportedBytes >= PROGRESS_BYTE_INTERVAL) {
                                lastReportedBytes = extractedBytes
                                onProgress(extractedFiles, extractedBytes, computePercent())
                            }
                        }
                    }
                    extractedFiles += 1
                    lastReportedBytes = extractedBytes
                    onProgress(extractedFiles, extractedBytes, computePercent())
                }
                zis.closeEntry()
            }
        }

        if (entriesSeen == 0) {
            throw InvalidZipArchiveException("Selected file is not a valid ZIP archive")
        }
    }

    /**
     * Extracts a ZIP archive into [stagingDir], retrying with fallback charsets strictly on
     * [ZipEntryCharsetException] after wiping partial staging state.
     */
    @Throws(IOException::class)
    fun extractZipWithFallback(
        openStream: () -> InputStream,
        stagingDir: File,
        totalArchiveBytes: Long? = null,
        maxExtractedBytes: Long = DEFAULT_MAX_EXTRACTED_BYTES,
        charsets: List<Charset> = zipFallbackCharsets(),
        checkCancelled: () -> Unit = {},
        onProgress: (extractedFiles: Int, extractedBytes: Long, progressPercent: Int?) -> Unit =
            { _, _, _ -> },
    ) {
        require(charsets.isNotEmpty()) { "At least one ZIP charset is required" }
        for (index in charsets.indices) {
            checkCancelled()
            if (stagingDir.exists() && !stagingDir.deleteRecursively()) {
                throw IOException("Failed to reset staging directory: ${stagingDir.path}")
            }
            if (!stagingDir.mkdirs()) {
                throw IOException("Cannot create staging directory: ${stagingDir.path}")
            }
            try {
                openStream().use { stream ->
                    extractZipStream(
                        inputStream = stream,
                        stagingDir = stagingDir,
                        charset = charsets[index],
                        totalArchiveBytes = totalArchiveBytes,
                        maxExtractedBytes = maxExtractedBytes,
                        checkCancelled = checkCancelled,
                        onProgress = onProgress,
                    )
                }
                return
            } catch (charsetError: ZipEntryCharsetException) {
                if (index == charsets.lastIndex) {
                    throw charsetError
                }
            }
        }
    }

    /**
     * Atomically promotes the resolved retail root inside [stagingDir] (unwrapping up to
     * [MAX_WRAPPER_UNWRAP_DEPTH] single-directory wrappers) into `<internalFilesDir>/game`.
     * Leaves any prior `game` directory untouched if [stagingDir] is invalid.
     */
    @Throws(IOException::class)
    fun promoteStagingDir(internalFilesDir: File, stagingDir: File): File {
        return promoteStagingDirWithRenamer(internalFilesDir, stagingDir) { src, dst ->
            src.renameTo(dst)
        }
    }

    @Throws(IOException::class)
    internal fun promoteStagingDirWithRenamer(
        internalFilesDir: File,
        stagingDir: File,
        renameDir: (File, File) -> Boolean,
    ): File {
        val retailRoot = resolveRetailRoot(stagingDir)
            ?: throw MissingRetailMarkersException("Staging directory is missing TRUCK.INI or COMMON/")
        val target = gameDir(internalFilesDir)
        val backup = File(internalFilesDir, "$GAME_DIR_NAME.old")
        if (backup.exists() && !backup.deleteRecursively()) {
            throw IOException("Failed to remove stale backup directory: ${backup.path}")
        }
        val hadExistingTarget = target.exists()
        if (hadExistingTarget && !renameDir(target, backup)) {
            throw IOException("Failed to back up existing target directory: ${target.path}")
        }
        if (!renameDir(retailRoot, target)) {
            if (hadExistingTarget) {
                renameDir(backup, target)
            }
            throw IOException("Failed to rename ${retailRoot.path} -> ${target.path}")
        }
        if (hadExistingTarget) {
            runCatching { backup.deleteRecursively() }
        }
        if (retailRoot != stagingDir) {
            runCatching { stagingDir.deleteRecursively() }
        }
        return target
    }
}
