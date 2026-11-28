package com.example.mi_app

import org.junit.Assert.*
import org.junit.Test

class DetectorClassContractTest {
    private fun config(): MutableMap<String, Any> = mutableMapOf(
        "taxonomy" to DetectorClassContract.FOUR_TAXONOMY,
        "num_classes" to 4,
        "canonical_taxonomy" to "magicvision-campus22-v1",
        "model_to_canonical_class_ids" to listOf(0, 10, 5, 13),
    )

    @Test fun fourIndicesMapToTheIntendedBehaviorIds() {
        val mapping = DetectorClassContract.mappingFor(config(), DetectorClassContract.fourNames)
        assertEquals(listOf(0, 10, 5, 13), mapping)
        assertEquals(13, DetectorClassContract.canonicalId(3, mapping))
        assertNull(DetectorClassContract.canonicalId(4, mapping))
        assertFalse(mapping.contains(14))
    }

    @Test fun nativePresenceGateAcceptsOnlyFourIntegerModelIds() {
        assertTrue((0..3).all { DetectorClassContract.isValidModelClass(it.toFloat(), 4) })
        for (invalid in listOf(-1f, 4f, 10f, 1.5f, Float.NaN, Float.POSITIVE_INFINITY)) {
            assertFalse(DetectorClassContract.isValidModelClass(invalid, 4))
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun glassDoorAliasIsRejected() {
        val invalid = config().also { it["model_to_canonical_class_ids"] = listOf(0, 10, 5, 14) }
        DetectorClassContract.mappingFor(invalid, DetectorClassContract.fourNames)
    }

    @Test(expected = IllegalArgumentException::class)
    fun fractionalMappingIsRejectedRatherThanTruncated() {
        val invalid = config().also { it["model_to_canonical_class_ids"] = listOf(0, 10, 5, 13.5) }
        DetectorClassContract.mappingFor(invalid, DetectorClassContract.fourNames)
    }
}
