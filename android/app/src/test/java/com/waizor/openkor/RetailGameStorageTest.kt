package com.waizor.openkor

import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.nio.charset.Charset
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.util.concurrent.CancellationException
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class RetailGameStorageTest {
    private fun newTempDir(prefix: String): File =
        Files.createTempDirectory(prefix).toFile()

    private fun populateValid(dir: File, iniName: String = "TRUCK.INI", commonName: String = "COMMON") {
        File(dir, commonName).mkdirs()
        File(dir, iniName).writeText("[INSTALL]\r\n")
    }

    private fun buildZip(
        entries: List<Pair<String, ByteArray?>>,
        charset: Charset = StandardCharsets.UTF_8,
    ): ByteArray {
        val out = ByteArrayOutputStream()
        ZipOutputStream(out, charset).use { zos ->
            for ((name, content) in entries) {
                zos.putNextEntry(ZipEntry(name))
                if (content != null) {
                    zos.write(content)
                }
                zos.closeEntry()
            }
        }
        return out.toByteArray()
    }

    @Test
    fun findExistingGameDirPrefersInternalOverExternalAndValidatesCaseInsensitively() {
        val root = newTempDir("openkor_storage_")
        try {
            val internal = File(root, "internal").apply { mkdirs() }
            val external = File(root, "external").apply { mkdirs() }

            assertNull(RetailGameStorage.findExistingGameDir(internal, external))

            val extGame = RetailGameStorage.gameDir(external)
            populateValid(extGame, iniName = "truck.ini", commonName = "common")
            assertEquals(extGame, RetailGameStorage.findExistingGameDir(internal, external))

            val intGame = RetailGameStorage.gameDir(internal)
            populateValid(intGame)
            assertEquals(intGame, RetailGameStorage.findExistingGameDir(internal, external))

            // Corrupted internal dir (missing COMMON) falls back to valid external dir.
            File(intGame, "COMMON").deleteRecursively()
            assertEquals(extGame, RetailGameStorage.findExistingGameDir(internal, external))
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun validateSafeChildNameRejectsTraversalAndSeparators() {
        assertEquals("TRUCK.INI", RetailGameStorage.validateSafeChildName("TRUCK.INI"))
        assertThrows(IllegalArgumentException::class.java) {
            RetailGameStorage.validateSafeChildName(null)
        }
        assertThrows(IllegalArgumentException::class.java) {
            RetailGameStorage.validateSafeChildName("")
        }
        assertThrows(IllegalArgumentException::class.java) {
            RetailGameStorage.validateSafeChildName("   ")
        }
        assertThrows(IllegalArgumentException::class.java) {
            RetailGameStorage.validateSafeChildName("..")
        }
        assertThrows(IllegalArgumentException::class.java) {
            RetailGameStorage.validateSafeChildName(".")
        }
        assertThrows(IllegalArgumentException::class.java) {
            RetailGameStorage.validateSafeChildName("../escape")
        }
        assertThrows(IllegalArgumentException::class.java) {
            RetailGameStorage.validateSafeChildName("a\\b")
        }
        assertThrows(IllegalArgumentException::class.java) {
            RetailGameStorage.validateSafeChildName("a\u0000b")
        }
    }

    @Test
    fun resolveSafeChildAllowsValidChildAndBlocksEscapingSymlink() {
        val root = newTempDir("openkor_resolve_child_")
        try {
            val dest = File(root, "staging").apply { mkdirs() }
            val outside = File(root, "outside").apply { mkdirs() }

            val okChild = RetailGameStorage.resolveSafeChild(dest, "TRUCK.INI")
            assertEquals(File(dest.canonicalFile, "TRUCK.INI"), okChild)

            Files.createSymbolicLink(File(dest, "escape_link").toPath(), outside.toPath())
            assertThrows(SecurityException::class.java) {
                RetailGameStorage.resolveSafeChild(dest, "escape_link")
            }
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun resolveRetailRootUnwrapsUpToTwoLevelsAndRejectsAmbiguousOrTooDeep() {
        val root = newTempDir("openkor_unwrap_")
        try {
            // Depth 0 (flat).
            val d0 = File(root, "d0").apply { mkdirs() }
            populateValid(d0)
            assertEquals(d0, RetailGameStorage.resolveRetailRoot(d0))

            // Depth 1 with case-insensitive OS metadata alongside wrapper.
            val d1 = File(root, "d1").apply { mkdirs() }
            File(d1, "__macosx").mkdirs()
            File(d1, ".ds_store").writeText("junk")
            File(d1, "THUMBS.DB").writeText("junk")
            File(d1, "._TRUCK.INI").writeText("junk")
            val d1Inner = File(d1, "Hard Truck 2").apply { mkdirs() }
            populateValid(d1Inner)
            assertEquals(d1Inner, RetailGameStorage.resolveRetailRoot(d1))

            // Depth 2.
            val d2 = File(root, "d2").apply { mkdirs() }
            val d2Inner = File(d2, "outer/inner").apply { mkdirs() }
            populateValid(d2Inner)
            assertEquals(d2Inner, RetailGameStorage.resolveRetailRoot(d2))

            // Depth 3 rejected.
            val d3 = File(root, "d3").apply { mkdirs() }
            val d3Inner = File(d3, "a/b/c").apply { mkdirs() }
            populateValid(d3Inner)
            assertNull(RetailGameStorage.resolveRetailRoot(d3))

            // Multiple non-metadata siblings rejected.
            val multi = File(root, "multi").apply { mkdirs() }
            val multiInner = File(multi, "HT2").apply { mkdirs() }
            populateValid(multiInner)
            File(multi, "extra.txt").writeText("sibling")
            assertNull(RetailGameStorage.resolveRetailRoot(multi))
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun promoteStagingDirUnwrapsRemovesLeftoverStagingAndPreservesPriorTargetOnInvalidStaging() {
        val root = newTempDir("openkor_promote_")
        try {
            val internal = File(root, "internal").apply { mkdirs() }
            val priorTarget = RetailGameStorage.gameDir(internal).apply { mkdirs() }
            val priorSentinel = File(priorTarget, "keep_me.tmp").apply { writeText("old") }

            // Invalid staging must throw and leave prior target untouched.
            val staging = RetailGameStorage.stagingDir(internal).apply { mkdirs() }
            assertThrows(MissingRetailMarkersException::class.java) {
                RetailGameStorage.promoteStagingDir(internal, staging)
            }
            assertTrue(priorSentinel.exists())

            // Wrapped staging promotes inner root and cleans outer staging wrapper.
            val wrapped = File(staging, "KingOfTheRoad").apply { mkdirs() }
            populateValid(wrapped)
            val promoted = RetailGameStorage.promoteStagingDir(internal, staging)
            assertEquals(RetailGameStorage.gameDir(internal), promoted)
            assertTrue(RetailGameStorage.isValidRetailGameDir(promoted))
            assertFalse(staging.exists())
            assertFalse(priorSentinel.exists())

            // Stale staging cleanup removes leftover game.importing directory.
            staging.mkdirs()
            File(staging, "partial.bin").writeText("half")
            RetailGameStorage.cleanupStaleStaging(internal)
            assertFalse(staging.exists())
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun extractZipWithFallbackHandlesFlatWrappedWindowsBackslashDotPrefixMetadataAndProgress() {
        val root = newTempDir("openkor_zip_ok_")
        try {
            val internal = File(root, "internal").apply { mkdirs() }
            val staging = RetailGameStorage.stagingDir(internal)
            val iniBytes = "[INSTALL]\r\n".toByteArray()
            val resBytes = byteArrayOf(1, 2, 3, 4, 5)

            // Wrapped archive with Windows `\` directory entries, `./` prefix, and macOS/Windows junk.
            val zipBytes = buildZip(
                listOf(
                    "./" to null,
                    "./Hard Truck 2\\TRUCK.INI" to iniBytes,
                    "Hard Truck 2\\COMMON\\" to null,
                    "Hard Truck 2\\COMMON\\COMMON.RES" to resBytes,
                    "__MACOSX/Hard Truck 2/._TRUCK.INI" to byteArrayOf(9, 9),
                    "Hard Truck 2/__macosx/ignored.bin" to byteArrayOf(8),
                    "Hard Truck 2/.ds_store" to byteArrayOf(7),
                    "Hard Truck 2/THUMBS.DB" to byteArrayOf(6),
                    "Hard Truck 2/._COMMON.RES" to byteArrayOf(5),
                ),
            )

            val reportedPercents = mutableListOf<Int>()
            var lastFiles = 0
            var lastBytes = 0L
            RetailGameStorage.extractZipWithFallback(
                openStream = { ByteArrayInputStream(zipBytes) },
                stagingDir = staging,
                totalArchiveBytes = zipBytes.size.toLong(),
                onProgress = { files, bytes, pct ->
                    lastFiles = files
                    lastBytes = bytes
                    assertNotNull(pct)
                    reportedPercents.add(pct!!)
                },
            )

            assertEquals(2, lastFiles)
            assertEquals((iniBytes.size + resBytes.size).toLong(), lastBytes)
            assertTrue(reportedPercents.isNotEmpty())
            assertTrue(reportedPercents.all { it in 0..100 })
            assertTrue(reportedPercents.last() > 0)

            val promoted = RetailGameStorage.promoteStagingDir(internal, staging)
            assertTrue(RetailGameStorage.isValidRetailGameDir(promoted))
            assertArrayEquals(iniBytes, File(promoted, "TRUCK.INI").readBytes())
            assertArrayEquals(resBytes, File(promoted, "COMMON/COMMON.RES").readBytes())
            assertFalse(File(promoted, ".ds_store").exists())
            assertFalse(File(promoted, "THUMBS.DB").exists())
            assertFalse(File(promoted, "._COMMON.RES").exists())
            assertFalse(File(promoted, "__macosx").exists())
            assertFalse(staging.exists())
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun extractZipWithFallbackRetriesCp866AfterPartialUtf8Extraction() {
        val root = newTempDir("openkor_zip_cp866_")
        try {
            val internal = File(root, "internal").apply { mkdirs() }
            val staging = RetailGameStorage.stagingDir(internal)
            val cp866 = Charset.forName("IBM866")
            val saveBytes = "SAVE".toByteArray()

            // First entry is ASCII (written during pass 1), second has CP866 Cyrillic (triggers retry).
            val zipBytes = buildZip(
                entries = listOf(
                    "Дальнобойщики 2/TRUCK.INI" to "[INSTALL]\r\n".toByteArray(),
                    "Дальнобойщики 2/COMMON/" to null,
                    "Дальнобойщики 2/COMMON/data.res" to byteArrayOf(42),
                    "Дальнобойщики 2/Водитель.pl1" to saveBytes,
                ),
                charset = cp866,
            )

            // Also add an ASCII entry first so pass 1 actually writes to staging before failing.
            val mixedZipBytes = buildZip(
                entries = listOf(
                    "outer/ascii_first.txt" to "hi".toByteArray(),
                    "outer/Дальнобойщики 2/TRUCK.INI" to "[INSTALL]\r\n".toByteArray(),
                    "outer/Дальнобойщики 2/COMMON/" to null,
                    "outer/Дальнобойщики 2/Водитель.pl1" to saveBytes,
                ),
                charset = cp866,
            )

            var opens1 = 0
            RetailGameStorage.extractZipWithFallback(
                openStream = {
                    opens1 += 1
                    ByteArrayInputStream(zipBytes)
                },
                stagingDir = staging,
            )
            assertEquals(2, opens1)
            val promoted = RetailGameStorage.promoteStagingDir(internal, staging)
            assertTrue(RetailGameStorage.isValidRetailGameDir(promoted))
            assertArrayEquals(saveBytes, File(promoted, "Водитель.pl1").readBytes())

            // Verify partial staging from UTF-8 pass 1 is wiped cleanly before CP866 pass 2.
            var opens2 = 0
            val pass1Sentinel = File(staging, "stale_from_pass1.txt")
            RetailGameStorage.extractZipWithFallback(
                openStream = {
                    opens2 += 1
                    ByteArrayInputStream(mixedZipBytes)
                },
                stagingDir = staging,
                onProgress = { _, _, _ ->
                    if (opens2 == 1 && !pass1Sentinel.exists()) {
                        pass1Sentinel.writeText("leftover")
                    }
                },
            )
            assertEquals(2, opens2)
            assertFalse(pass1Sentinel.exists())
            assertEquals("hi", File(staging, "outer/ascii_first.txt").readText())
            assertArrayEquals(saveBytes, File(staging, "outer/Дальнобойщики 2/Водитель.pl1").readBytes())
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun extractZipWithFallbackRejectsZipSlipDriveAbsoluteAndDoesNotRetry() {
        val root = newTempDir("openkor_zip_slip_")
        try {
            val staging = File(root, "staging")
            val badNames = listOf(
                "../evil.txt",
                "a/../../evil.txt",
                "a/../b.txt",
                "/etc/passwd",
                "C:\\Windows\\evil.txt",
                "./C:/Windows/evil.txt",
                "a//b.txt",
            )
            for (badName in badNames) {
                val zipBytes = buildZip(listOf(badName to "x".toByteArray()))
                var opens = 0
                assertThrows(IllegalArgumentException::class.java) {
                    RetailGameStorage.extractZipWithFallback(
                        openStream = {
                            opens += 1
                            ByteArrayInputStream(zipBytes)
                        },
                        stagingDir = staging,
                    )
                }
                assertEquals("Path rejection must not trigger charset retry for $badName", 1, opens)
            }
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun extractZipWithFallbackRejectsFileDirCollisionsZipBombCancellationAndNonZip() {
        val root = newTempDir("openkor_zip_errors_")
        try {
            val staging = File(root, "staging")

            // File -> directory collision (`foo` then `foo/bar.txt`).
            val fileThenDir = buildZip(
                listOf(
                    "foo" to "file".toByteArray(),
                    "foo/bar.txt" to "nested".toByteArray(),
                ),
            )
            assertThrows(IOException::class.java) {
                RetailGameStorage.extractZipWithFallback(
                    openStream = { ByteArrayInputStream(fileThenDir) },
                    stagingDir = staging,
                )
            }

            // Directory -> file collision (`foo/` then `foo`).
            val dirThenFile = buildZip(
                listOf(
                    "foo/" to null,
                    "foo" to "file".toByteArray(),
                ),
            )
            assertThrows(IOException::class.java) {
                RetailGameStorage.extractZipWithFallback(
                    openStream = { ByteArrayInputStream(dirThenFile) },
                    stagingDir = staging,
                )
            }

            // Zip Bomb decompressed-size cap fails closed for normal, skipped metadata, and dir entries.
            val payload = ByteArray(4096) { 0x41 }
            for (bombEntry in listOf("big.bin", "__MACOSX/bomb.bin", "COMMON/")) {
                val bombZip = buildZip(listOf(bombEntry to payload))
                assertThrows(IOException::class.java) {
                    RetailGameStorage.extractZipWithFallback(
                        openStream = { ByteArrayInputStream(bombZip) },
                        stagingDir = staging,
                        maxExtractedBytes = 1024L,
                    )
                }
            }

            // Cancellation aborts immediately without retrying fallback charset.
            val okZip = buildZip(listOf("TRUCK.INI" to "[INSTALL]\r\n".toByteArray()))
            var cancelOpens = 0
            var checks = 0
            assertThrows(CancellationException::class.java) {
                RetailGameStorage.extractZipWithFallback(
                    openStream = {
                        cancelOpens += 1
                        ByteArrayInputStream(okZip)
                    },
                    stagingDir = staging,
                    checkCancelled = {
                        checks += 1
                        if (checks >= 2) throw CancellationException("user cancelled")
                    },
                )
            }
            assertEquals(1, cancelOpens)

            // Non-ZIP and empty files fail with InvalidZipArchiveException.
            for (badBytes in listOf(ByteArray(0), "not a zip file at all".toByteArray())) {
                assertThrows(InvalidZipArchiveException::class.java) {
                    RetailGameStorage.extractZipWithFallback(
                        openStream = { ByteArrayInputStream(badBytes) },
                        stagingDir = staging,
                    )
                }
            }

            // Corrupted ZIP stream (truncated inside DEFLATE payload) must not retry fallback charsets.
            val truncatedZip = okZip.copyOf(42)
            var corruptOpens = 0
            assertThrows(IOException::class.java) {
                RetailGameStorage.extractZipWithFallback(
                    openStream = {
                        corruptOpens += 1
                        ByteArrayInputStream(truncatedZip)
                    },
                    stagingDir = staging,
                )
            }
            assertEquals(1, corruptOpens)
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun promoteStagingDirRollsBackBackupWhenStagingRenameFails() {
        val root = createTempDirectory("openkor_promote_rollback").toFile()
        try {
            val existingGame = File(root, "game")
            File(existingGame, "COMMON").mkdirs()
            File(existingGame, "TRUCK.INI").writeText("existing-ini")
            File(existingGame, "DRIVER.PL1").writeText("existing-save")

            val staging = File(root, "staging")
            File(staging, "COMMON").mkdirs()
            File(staging, "TRUCK.INI").writeText("new-ini")

            var failed = false
            try {
                RetailGameStorage.promoteStagingDirWithRenamer(root, staging) { src, dst ->
                    if (src == staging && dst == existingGame) {
                        false
                    } else {
                        src.renameTo(dst)
                    }
                }
            } catch (_: IOException) {
                failed = true
            }

            assertTrue(failed)
            assertTrue(existingGame.isDirectory)
            assertEquals("existing-save", File(existingGame, "DRIVER.PL1").readText())
            assertEquals("existing-ini", File(existingGame, "TRUCK.INI").readText())
            assertFalse(File(root, "game.old").exists())
        } finally {
            root.deleteRecursively()
        }
    }
}
