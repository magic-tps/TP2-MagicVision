package com.example.mi_app

import org.junit.Assert.*
import org.junit.Test

class SemanticModelContractTest {
    private fun config(): MutableMap<String, Any> = mutableMapOf(
        "schema_version" to 1,
        "model_asset" to SemanticModelContract.MODEL_ASSET,
        "runtime" to "onnxruntime", "runtime_version" to "1.23.2",
        "precision" to "FP32", "execution_provider" to "CPUExecutionProvider",
        "activation" to "sigmoid", "background" to "implicit",
        "labels" to listOf("person", "trash_can", "stairs", "door"),
        "canonical_class_ids" to listOf(0, 10, 5, 13),
        "thresholds" to listOf(0.8, 0.1, 0.1, 0.1),
        "input" to mapOf("name" to "rgb_nchw_0_1", "shape" to listOf(1, 3, 640, 640),
            "dtype" to "float32", "layout" to "NCHW", "channels" to "RGB", "scale" to 1.0 / 255),
        "output" to mapOf("name" to "four_class_logits", "shape" to listOf(1, 4, 80, 80),
            "dtype" to "float32", "format" to "class_logits"),
        "onnx_sha256" to "466e0c9d6723d13ba0f9e9e17dedc8b46050ea87fb3b3254ef782b0e31ec3c1c",
        "source_sha256" to "c8bf906478ee23e462ebd88e33ccb559510013c2640921aa73c90d8f2a119b2d",
        "onnx_size_bytes" to 149924459,
    )

    @Test fun acceptsExactlyTheFourClassLogitContract() {
        val spec = SemanticModelContract.validate(config())
        assertEquals(149924459L, spec.size)
        assertEquals("466e0c9d6723d13ba0f9e9e17dedc8b46050ea87fb3b3254ef782b0e31ec3c1c", spec.hash)
        assertEquals(listOf(0L, 10L, 5L, 13L), SemanticModelContract.canonicalIds)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsDetectorTensorNames() {
        val input = (config()["input"] as Map<*, *>).toMutableMap().also { it["name"] = "images" }
        SemanticModelContract.validate(config().also { it["input"] = input })
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsChangedChannelOrder() {
        SemanticModelContract.validate(config().also { it["canonical_class_ids"] = listOf(0, 10, 13, 5) })
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsFractionalShapeRatherThanTruncatingIt() {
        val output = (config()["output"] as Map<*, *>).toMutableMap().also { it["shape"] = listOf(1, 4, 80, 80.5) }
        SemanticModelContract.validate(config().also { it["output"] = output })
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsDifferentActivation() {
        SemanticModelContract.validate(config().also { it["activation"] = "softmax" })
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsUnvalidatedThresholds() {
        SemanticModelContract.validate(config().also { it["thresholds"] = listOf(0.5, 0.5, 0.5, 0.5) })
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsAZeroByteGraph() {
        SemanticModelContract.validate(config().also { it["onnx_size_bytes"] = 0 })
    }
}
