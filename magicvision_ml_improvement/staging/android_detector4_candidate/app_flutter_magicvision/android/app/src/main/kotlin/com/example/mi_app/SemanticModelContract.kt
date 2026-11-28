package com.example.mi_app

/** Static four-logit graph contract. Masks are decoded from these logits in Dart. */
object SemanticModelContract {
    const val CONFIG_ASSET = "assets/models/priority4_segmentation/model_config.json"
    const val MODEL_ASSET = "assets/models/priority4_segmentation/semantic.onnx"
    const val INPUT_NAME = "rgb_nchw_0_1"
    const val OUTPUT_NAME = "four_class_logits"
    val inputShape = listOf(1L, 3L, 640L, 640L)
    val outputShape = listOf(1L, 4L, 80L, 80L)
    val labels = listOf("person", "trash_can", "stairs", "door")
    val canonicalIds = listOf(0L, 10L, 5L, 13L)
    val thresholds = listOf(0.8, 0.1, 0.1, 0.1)

    data class Spec(val hash: String, val size: Long, val sourceHash: String)

    private fun integerList(value: Any?): List<Long> {
        val values = value as? List<*> ?: throw IllegalArgumentException("Dimensiones semanticas ausentes")
        return values.map {
            val number = it as? Number ?: throw IllegalArgumentException("Dimension semantica invalida")
            val numeric = number.toDouble()
            require(numeric.isFinite() && numeric == number.toLong().toDouble())
            number.toLong()
        }
    }

    fun validate(config: Map<*, *>): Spec {
        require(config["schema_version"] == 1 && config["model_asset"] == MODEL_ASSET)
        require(config["runtime"] == "onnxruntime" && config["runtime_version"] == "1.23.2")
        require(config["precision"] == "FP32" && config["execution_provider"] == "CPUExecutionProvider")
        require(config["activation"] == "sigmoid" && config["background"] == "implicit")
        require(config["labels"] == labels && integerList(config["canonical_class_ids"]) == canonicalIds)
        val actualThresholds = (config["thresholds"] as? List<*>)?.map { (it as? Number)?.toDouble() }
        require(actualThresholds == thresholds) { "Umbrales semanticos incompatibles" }
        val input = config["input"] as? Map<*, *> ?: throw IllegalArgumentException("Input semantico ausente")
        val output = config["output"] as? Map<*, *> ?: throw IllegalArgumentException("Output semantico ausente")
        require(input["name"] == INPUT_NAME && integerList(input["shape"]) == inputShape)
        require(input["dtype"] == "float32" && input["layout"] == "NCHW" && input["channels"] == "RGB")
        require((input["scale"] as? Number)?.toDouble() == 1.0 / 255.0)
        require(output["name"] == OUTPUT_NAME && integerList(output["shape"]) == outputShape)
        require(output["dtype"] == "float32" && output["format"] == "class_logits")
        val hash = config["onnx_sha256"] as? String ?: throw IllegalArgumentException("Hash semantico ausente")
        val sourceHash = config["source_sha256"] as? String ?: throw IllegalArgumentException("Fuente semantica ausente")
        require(hash.matches(Regex("[a-f0-9]{64}")) && sourceHash.matches(Regex("[a-f0-9]{64}")))
        val size = config["onnx_size_bytes"] as? Number ?: throw IllegalArgumentException("Tamano semantico ausente")
        require(size.toLong() > 0 && size.toDouble() == size.toLong().toDouble())
        return Spec(hash, size.toLong(), sourceHash)
    }
}
