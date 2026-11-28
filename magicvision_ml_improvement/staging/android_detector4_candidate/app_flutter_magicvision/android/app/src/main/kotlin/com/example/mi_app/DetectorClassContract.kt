package com.example.mi_app

/** Validates model IDs before any behavior, threshold or speech uses them. */
internal object DetectorClassContract {
    const val FOUR_TAXONOMY = "magicvision-priority4-detector-v1"
    val fourNames = listOf("person", "trash_can", "stairs", "door")
    val fourCanonicalIds = listOf(0, 10, 5, 13)

    fun mappingFor(config: Map<*, *>, labels: List<*>): List<Int> {
        val count = (config["num_classes"] as? Number)?.toDouble()
        if (config["taxonomy"] == "magicvision-campus22-v1" && count == 22.0) {
            require(labels.size == 22 && !config.containsKey("model_to_canonical_class_ids"))
            return (0 until 22).toList()
        }
        require(config["taxonomy"] == FOUR_TAXONOMY && count == 4.0)
        require(config["canonical_taxonomy"] == "magicvision-campus22-v1")
        require(labels == fourNames)
        val raw = config["model_to_canonical_class_ids"] as? List<*> ?: error("Class mapping missing")
        val mapping = raw.map {
            val value = (it as? Number)?.toDouble() ?: error("Class mapping must contain integers")
            require(value.isFinite() && value == value.toInt().toDouble())
            value.toInt()
        }
        require(mapping == fourCanonicalIds)
        return mapping
    }

    fun canonicalId(modelId: Int, mapping: List<Int>): Int? = mapping.getOrNull(modelId)
    fun isValidModelClass(value: Float, count: Int): Boolean =
        value.isFinite() && value >= 0f && value < count && value == value.toInt().toFloat()
}
