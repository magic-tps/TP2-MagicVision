package com.example.mi_app

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.os.Handler
import android.os.Looper
import io.flutter.FlutterInjector
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.io.FileNotFoundException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import org.json.JSONArray
import org.json.JSONObject

/** One serial worker owns the session; tensors/results are closed after each run. */
class LocalInferenceBridge(context: Context, messenger: BinaryMessenger) {
    private val context = context.applicationContext
    private val channel = MethodChannel(messenger, "magicvision/local_inference")
    private val worker = Executors.newSingleThreadExecutor()
    private val main = Handler(Looper.getMainLooper())
    private val busy = AtomicBoolean(false)
    private val destroyed = AtomicBoolean(false)
    private var session: OrtSession? = null
    private var depthSession: OrtSession? = null
    private var depthHash: String? = null
    private var segmentationSession: OrtSession? = null
    private var environment: OrtEnvironment? = null
    private var modelHash: String? = null
    private var activeSpec: DetectorSpec? = null
    private data class DetectorSpec(
        val modeId: String, val asset: String, val configAsset: String,
        val labelsAsset: String, val hash: String, val size: Long,
        val confidence: Float, val labels: List<String>, val classCount: Int,
        val modelFile: File,
        val segmentation: SegmentationSpec?,
    )
    private data class SegmentationSpec(
        val contract: SemanticModelContract.Spec, val modelFile: File,
    )
    private class RollbackFailed(cause: Exception) : Exception(
        "No se pudo restaurar el detector anterior", cause)
    // The serial worker owns this buffer until every graph and the tensor close.
    private var inputBuffer: ByteBuffer? = null
    private var confidenceThreshold = 0.3f
    private var detectorClassCount = 22
    private val inputShape = longArrayOf(1, 3, 640, 640)
    private val outputShape = longArrayOf(1, 300, 6)
    private val depthOutputShape = longArrayOf(1, 1, 640, 640)
    private val segmentationOutputShape = SemanticModelContract.outputShape.toLongArray()

    init { channel.setMethodCallHandler(::handle) }

    private fun handle(call: MethodCall, result: MethodChannel.Result) {
        if (destroyed.get()) {
            result.error("disposed", "Detector cerrado", null)
            return
        }
        if (call.method == "dispose") {
            worker.execute {
                closeSession()
                main.post { result.success(null) }
            }
            return
        }
        if (call.method != "initialize" && call.method != "infer") {
            result.notImplemented()
            return
        }
        if (!busy.compareAndSet(false, true)) {
            result.error("busy", "Operacion ONNX en curso", null)
            return
        }
        worker.execute {
            try {
                val response = if (call.method == "initialize") initialize(call) else infer(call)
                main.post { result.success(response) }
            } catch (error: Exception) {
                val code = when (error) {
                    is RollbackFailed -> "model_rollback_failed"
                    is FileNotFoundException -> "model_missing"
                    is OrtException -> if (call.method == "initialize") "model_corrupt" else "runtime_failure"
                    is IllegalArgumentException -> if (call.method == "initialize") "model_contract" else "unexpected_tensor"
                    else -> "runtime_failure"
                }
                // Never forward image/tensor contents in error details.
                main.post { result.error(code, error.message ?: "Fallo ONNX local", null) }
            } finally {
                busy.set(false)
            }
        }
    }

    private fun initialize(call: MethodCall): Map<String, Any> {
        val modeId = requireNotNull(call.argument<String>("mode_id"))
        val folder = when (modeId) {
            "essential" -> "priority4"
            "complete" -> "general22"
            else -> throw IllegalArgumentException("Modo de detector desconocido")
        }
        val prefix = "assets/models/$folder"
        val asset = requireNotNull(call.argument<String>("model_asset"))
        val configAsset = requireNotNull(call.argument<String>("config_asset"))
        val labelsAsset = requireNotNull(call.argument<String>("labels_asset"))
        require(asset == "$prefix/best.onnx" && configAsset == "$prefix/model_config.json" &&
            labelsAsset == "$prefix/labels.txt") { "Assets del detector incompatibles" }
        val config = requireNotNull(call.argument<Map<String, Any>>("config"))
        val depthConfig = requireNotNull(call.argument<Map<String, Any>>("depth_config"))
        // The APK's own configuration is authoritative; do not accept a hash or
        // label contract supplied independently from the selected asset folder.
        require(equivalentJson(config, readJsonAsset(configAsset))) { "Configuracion del asset incompatible" }
        require(equivalentJson(depthConfig, readJsonAsset("assets/models/depth_config.json")))
        val requestedDepthHash = requireNotNull(depthConfig["onnx_sha256"] as? String)
        require(requestedDepthHash.matches(Regex("[a-f0-9]{64}")))
        require(depthConfig["model_name"] == "YOLO26m Depth" && depthConfig["precision"] == "FP32")
        require(depthConfig["runtime_version"] == "1.23.2")
        require(depthConfig["distance_units"] == "uncalibrated" && depthConfig["camera_calibration"] == null)
        val hash = requireNotNull(config["onnx_sha256"] as? String)
        require(hash.matches(Regex("[a-f0-9]{64}"))) { "Hash ONNX invalido" }
        require(config["precision"] == "FP32" && config["runtime_version"] == "1.23.2")
        val requestedConfidence = requireNotNull(config["confidence_threshold"] as? Number).toFloat()
        require(requestedConfidence.isFinite() && requestedConfidence > 0f && requestedConfidence < 1f)
        val expectedLabels = config["labels"] as? List<*> ?: error("Etiquetas ausentes")
        val requestedClassMapping = DetectorClassContract.mappingFor(config, expectedLabels)
        require(requestedClassMapping == if (modeId == "essential") DetectorClassContract.fourCanonicalIds
            else (0 until 22).toList()) { "Clases incompatibles con el modo" }
        val input = config["input"] as? Map<*, *> ?: error("Input ausente")
        val output = config["output"] as? Map<*, *> ?: error("Output ausente")
        require(input["name"] == "images" && output["name"] == "output0")
        require((input["shape"] as? List<*>)?.map { (it as Number).toLong() } == inputShape.toList())
        require((output["shape"] as? List<*>)?.map { (it as Number).toLong() } == outputShape.toList())
        val labels = readAsset(labelsAsset).lineSequence().toList().let {
            if (it.lastOrNull() == "") it.dropLast(1) else it
        }
        require(labels == expectedLabels && labels.size == requestedClassMapping.size)
        val size = requireNotNull(config["onnx_size_bytes"] as? Number).toLong()
        val depthSize = requireNotNull(depthConfig["onnx_size_bytes"] as? Number).toLong()
        require(size > 0 && depthSize > 0)
        // Validate and cache files before releasing a usable detector.
        val modelFile = cachedModel(asset, hash, size)
        val depthFile = cachedModel("assets/models/yolo26m-depth.onnx", requestedDepthHash, depthSize)
        val segmentation = if (modeId == "essential") {
            val supplied = requireNotNull(call.argument<Map<String, Any>>("segmentation_config"))
            require(equivalentJson(supplied, readJsonAsset(SemanticModelContract.CONFIG_ASSET))) {
                "Configuracion semantica del asset incompatible"
            }
            val semantic = SemanticModelContract.validate(supplied)
            SegmentationSpec(semantic, cachedModel(SemanticModelContract.MODEL_ASSET, semantic.hash, semantic.size))
        } else {
            require(call.argument<Any>("segmentation_config") == null) { "El modo ampliado no admite este segmentador" }
            null
        }
        val requested = DetectorSpec(modeId, asset, configAsset, labelsAsset, hash, size,
            requestedConfidence, labels, requestedClassMapping.size, modelFile, segmentation)
        if (session != null && requested == activeSpec) {
            require(requestedDepthHash == depthHash && depthSession != null)
            require((segmentationSession != null) == (segmentation != null))
            return readiness()
        }
        val env = environment ?: OrtEnvironment.getEnvironment().also {
            it.setTelemetry(false)
            require(it.version == "1.23.2") { "Version ONNX Runtime incompatible" }
            environment = it
        }
        if (inputBuffer == null) {
            inputBuffer = ByteBuffer.allocateDirect(1 * 3 * 640 * 640 * 4).order(ByteOrder.nativeOrder())
        }
        if (depthSession == null) {
            depthSession = openDepth(env, depthFile)
            depthHash = requestedDepthHash
        } else {
            require(depthHash == requestedDepthHash) { "No cambiar el modelo Depth compartido" }
        }
        val previous = activeSpec
        // Detector and semantic sessions form one mode. Shared Depth stays warm.
        closeDetector()
        try {
            openAndPublishDetector(env, requested)
        } catch (error: Exception) {
            if (previous != null) {
                try {
                    openAndPublishDetector(env, previous)
                } catch (rollback: Exception) {
                    closeDetector()
                    throw RollbackFailed(rollback)
                }
            }
            throw error
        }
        return readiness()
    }

    private fun createSession(env: OrtEnvironment, file: File): OrtSession =
        OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(4)
            options.setInterOpNumThreads(1)
            options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
            // CPU FP32 only. A switch never enables NNAPI/QNN/GPU implicitly.
            env.createSession(file.absolutePath, options)
        }

    private fun validateTensorContract(candidate: OrtSession, shape: LongArray,
        inputName: String = "images", outputName: String = "output0") {
        require(candidate.inputNames == setOf(inputName) && candidate.outputNames == setOf(outputName))
        val inputInfo = candidate.inputInfo[inputName]?.info as? TensorInfo
        val outputInfo = candidate.outputInfo[outputName]?.info as? TensorInfo
        require(inputInfo?.type == OnnxJavaType.FLOAT && inputInfo.shape.contentEquals(inputShape))
        require(outputInfo?.type == OnnxJavaType.FLOAT && outputInfo.shape.contentEquals(shape))
    }

    private fun warmup(env: OrtEnvironment, candidate: OrtSession, shape: LongArray,
        inputName: String = "images") {
        val buffer = requireNotNull(inputBuffer)
        buffer.clear()
        while (buffer.hasRemaining()) buffer.put(0)
        buffer.rewind()
        OnnxTensor.createTensor(env, buffer.asFloatBuffer(), inputShape).use { tensor ->
            candidate.run(mapOf(inputName to tensor)).use { values ->
                require((values[0].info as TensorInfo).shape.contentEquals(shape))
            }
        }
    }

    private fun openDetector(env: OrtEnvironment, spec: DetectorSpec): OrtSession {
        val candidate = createSession(env, spec.modelFile)
        try {
            validateTensorContract(candidate, outputShape)
            val metadataNames = candidate.metadata.customMetadata["names"] ?: error("ONNX sin clases")
            val graphLabels = Regex("['\"]([^'\"]+)['\"]").findAll(metadataNames)
                .map { it.groupValues[1] }.toList()
            require(graphLabels == spec.labels) { "Clases del grafo y labels.txt no coinciden" }
            warmup(env, candidate, outputShape)
            return candidate
        } catch (error: Exception) {
            candidate.close()
            throw error
        }
    }

    private fun openDepth(env: OrtEnvironment, file: File): OrtSession {
        val candidate = createSession(env, file)
        try {
            validateTensorContract(candidate, depthOutputShape)
            require(candidate.metadata.customMetadata["task"] == "depth")
            warmup(env, candidate, depthOutputShape)
            return candidate
        } catch (error: Exception) {
            candidate.close()
            throw error
        }
    }

    private fun openSegmentation(env: OrtEnvironment, spec: SegmentationSpec): OrtSession {
        val candidate = createSession(env, spec.modelFile)
        try {
            validateTensorContract(candidate, segmentationOutputShape,
                SemanticModelContract.INPUT_NAME, SemanticModelContract.OUTPUT_NAME)
            val metadata = candidate.metadata.customMetadata
            require(metadata["task"] == "semantic_segmentation" && metadata["activation"] == "sigmoid" &&
                metadata["background"] == "implicit" && metadata["output_channels"] == "4")
            require(metadata["checkpoint_sha256"] == spec.contract.sourceHash) { "Fuente del segmentador incompatible" }
            val graphLabels = JSONArray(requireNotNull(metadata["class_names"])).let { names ->
                (0 until names.length()).map { names.getString(it) }
            }
            require(graphLabels == SemanticModelContract.labels) { "Clases del segmentador incompatibles" }
            val thresholds = JSONObject(requireNotNull(metadata["thresholds"]))
            require(thresholds.length() == SemanticModelContract.labels.size)
            SemanticModelContract.labels.forEachIndexed { index, label ->
                require(thresholds.getDouble(label) == SemanticModelContract.thresholds[index])
            }
            warmup(env, candidate, segmentationOutputShape, SemanticModelContract.INPUT_NAME)
            return candidate
        } catch (error: Exception) {
            candidate.close()
            throw error
        }
    }

    private fun openAndPublishDetector(env: OrtEnvironment, spec: DetectorSpec) {
        val candidate = openDetector(env, spec)
        var semantic: OrtSession? = null
        try {
            semantic = spec.segmentation?.let { openSegmentation(env, it) }
            publishDetector(spec, candidate, semantic)
        } catch (error: Exception) {
            semantic?.close()
            candidate.close()
            throw error
        }
    }

    private fun publishDetector(spec: DetectorSpec, candidate: OrtSession, semantic: OrtSession?) {
        require((spec.segmentation != null) == (semantic != null))
        session = candidate
        segmentationSession = semantic
        activeSpec = spec
        modelHash = spec.hash
        confidenceThreshold = spec.confidence
        detectorClassCount = spec.classCount
    }

    private fun readAsset(asset: String): String {
        val key = FlutterInjector.instance().flutterLoader().getLookupKeyForAsset(asset)
        return context.assets.open(key).bufferedReader().use { it.readText() }
    }

    private fun readJsonAsset(asset: String): Any? = jsonValue(JSONObject(readAsset(asset)))

    private fun jsonValue(value: Any?): Any? = when (value) {
        null, JSONObject.NULL -> null
        is JSONObject -> value.keys().asSequence().associateWith { jsonValue(value.get(it)) }
        is JSONArray -> (0 until value.length()).map { jsonValue(value.get(it)) }
        else -> value
    }

    private fun equivalentJson(first: Any?, second: Any?): Boolean = when {
        first is Number && second is Number -> first.toDouble() == second.toDouble()
        first is Map<*, *> && second is Map<*, *> -> first.keys == second.keys &&
            first.all { (key, value) -> equivalentJson(value, second[key]) }
        first is List<*> && second is List<*> -> first.size == second.size &&
            first.indices.all { equivalentJson(first[it], second[it]) }
        else -> first == second
    }

    private fun readiness(): Map<String, Any> {
        val response = mutableMapOf<String, Any>(
        "model_sha256" to requireNotNull(modelHash), "runtime" to "onnxruntime",
        "mode_id" to requireNotNull(activeSpec).modeId,
        "model_asset" to requireNotNull(activeSpec).asset,
        "detector_class_count" to detectorClassCount,
        "depth_model_sha256" to requireNotNull(depthHash),
        "depth_output_shape" to depthOutputShape.toList(),
        "runtime_version" to requireNotNull(environment).version,
        "execution_provider" to "CPUExecutionProvider",
        // Compiled providers are capabilities, not proof of device/model support.
        "available_providers" to OrtEnvironment.getAvailableProviders().map { it.toString() },
        "input_shape" to inputShape.toList(), "output_shape" to outputShape.toList())
        activeSpec?.segmentation?.let { spec ->
            require(segmentationSession != null)
            response["segmentation_model_sha256"] = spec.contract.hash
            response["segmentation_output_shape"] = segmentationOutputShape.toList()
        }
        return response
    }

    private fun infer(call: MethodCall): Map<String, Any> {
        val active = session ?: throw IllegalArgumentException("Modelo no inicializado")
        require(call.argument<String>("model_sha256") == modelHash &&
            call.argument<String>("mode_id") == activeSpec?.modeId) { "El fotograma pertenece a otro detector" }
        val semanticSpec = activeSpec?.segmentation
        require(call.argument<String>("segmentation_model_sha256") == semanticSpec?.contract?.hash) {
            "El fotograma pertenece a otro segmentador"
        }
        val env = requireNotNull(environment)
        val requestId = requireNotNull(call.argument<String>("request_id"))
        val bytes = requireNotNull(call.argument<ByteArray>("tensor"))
        require(bytes.size == 1 * 3 * 640 * 640 * 4) { "Tensor de entrada incompatible" }
        require(ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN) { "Formato del dispositivo incompatible" }
        val buffer = requireNotNull(inputBuffer)
        require(buffer.capacity() == bytes.size) { "Buffer de entrada incompatible" }
        buffer.clear()
        buffer.put(bytes).rewind()
        val floats = buffer.asFloatBuffer()
        while (floats.hasRemaining()) {
            val value = floats.get()
            require(value.isFinite() && value >= 0f && value <= 1f) { "Valores del tensor invalidos" }
        }
        floats.rewind()
        return OnnxTensor.createTensor(env, floats, inputShape).use { tensor ->
            val started = System.nanoTime()
            val detection = active.run(mapOf("images" to tensor)).use { values ->
                val inferenceMs = (System.nanoTime() - started) / 1_000_000.0
                val output = values[0] as? OnnxTensor ?: error("Salida ONNX incompatible")
                require(output.info.type == OnnxJavaType.FLOAT && output.info.shape.contentEquals(outputShape))
                val data = output.floatBuffer
                val serialized = ByteBuffer.allocate(300 * 6 * 4).order(ByteOrder.LITTLE_ENDIAN)
                serialized.asFloatBuffer().put(data)
                mutableMapOf<String, Any>("request_id" to requestId,
                    "model_sha256" to requireNotNull(modelHash), "mode_id" to requireNotNull(activeSpec).modeId,
                    "output" to serialized.array(),
                    "output_shape" to outputShape.toList(), "inference_ms" to inferenceMs)
            }
            // Run the real semantic graph on the exact same frame even when the
            // detector is empty. Dart applies the accepted-detection policy to
            // masks after decoding; no rectangles are synthesized as masks.
            detection["segmentation_ms"] = 0.0
            if (semanticSpec != null) {
                val semanticStarted = System.nanoTime()
                requireNotNull(segmentationSession).run(mapOf(SemanticModelContract.INPUT_NAME to tensor)).use { values ->
                    val elapsedMs = (System.nanoTime() - semanticStarted) / 1_000_000.0
                    val output = values[0] as? OnnxTensor ?: error("Salida semantica incompatible")
                    require(output.info.type == OnnxJavaType.FLOAT && output.info.shape.contentEquals(segmentationOutputShape))
                    val serialized = ByteBuffer.allocate(4 * 80 * 80 * 4).order(ByteOrder.LITTLE_ENDIAN)
                    serialized.asFloatBuffer().put(output.floatBuffer)
                    detection["segmentation_output"] = serialized.array()
                    detection["segmentation_output_shape"] = segmentationOutputShape.toList()
                    detection["segmentation_model_sha256"] = semanticSpec.contract.hash
                    detection["segmentation_ms"] = elapsedMs
                }
            } else {
                require(segmentationSession == null)
            }
            // Depth cannot add an object to an empty detector result. Avoid the
            // second graph and dense map transfer for frames with no valid ROI.
            if (!hasValidDetection(detection["output"] as ByteArray, call)) {
                detection["depth_skipped"] = true
                detection["depth_ms"] = 0.0
                return@use detection
            }
            val depthStarted = System.nanoTime()
            requireNotNull(depthSession).run(mapOf("images" to tensor)).use { values ->
                val depthMs = (System.nanoTime() - depthStarted) / 1_000_000.0
                val output = values[0] as? OnnxTensor ?: error("Salida Depth incompatible")
                require(output.info.type == OnnxJavaType.FLOAT && output.info.shape.contentEquals(depthOutputShape))
                val data = output.floatBuffer
                val serialized = ByteBuffer.allocate(640 * 640 * 4).order(ByteOrder.LITTLE_ENDIAN)
                serialized.asFloatBuffer().put(data)
                detection["depth_output"] = serialized.array()
                detection["depth_output_shape"] = depthOutputShape.toList()
                detection["depth_ms"] = depthMs
                detection["depth_skipped"] = false
            }
            detection
        }
    }

    private fun hasValidDetection(output: ByteArray, call: MethodCall): Boolean {
        val threshold = requireNotNull(call.argument<Number>("confidence_threshold")).toFloat()
        require(threshold == confidenceThreshold) { "Umbral del detector incompatible" }
        val width = requireNotNull(call.argument<Number>("image_width")).toInt()
        val height = requireNotNull(call.argument<Number>("image_height")).toInt()
        val gain = requireNotNull(call.argument<Number>("gain")).toDouble()
        val padLeft = requireNotNull(call.argument<Number>("pad_left")).toInt()
        val padTop = requireNotNull(call.argument<Number>("pad_top")).toInt()
        require(width in 1..1280 && height in 1..1280 && gain.isFinite() && gain > 0)
        require(padLeft in 0..639 && padTop in 0..639)
        val data = ByteBuffer.wrap(output).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        while (data.hasRemaining()) {
            val x1 = data.get(); val y1 = data.get()
            val x2 = data.get(); val y2 = data.get()
            val score = data.get(); val classId = data.get()
            if (!x1.isFinite() || !y1.isFinite() || !x2.isFinite() || !y2.isFinite() ||
                !score.isFinite() || !classId.isFinite() || score <= threshold || score > 1f ||
                !DetectorClassContract.isValidModelClass(classId, detectorClassCount) ||
                x2 <= x1 || y2 <= y1) continue
            // Same clipping/letterbox removal as Dart's decodeLocalDetections.
            val left = ((x1 - padLeft) / gain / width).coerceIn(0.0, 1.0)
            val top = ((y1 - padTop) / gain / height).coerceIn(0.0, 1.0)
            val right = ((x2 - padLeft) / gain / width).coerceIn(0.0, 1.0)
            val bottom = ((y2 - padTop) / gain / height).coerceIn(0.0, 1.0)
            if (right > left && bottom > top) return true
        }
        return false
    }

    private fun cachedModel(asset: String, hash: String, size: Long): File {
        val directory = File(context.filesDir, "onnx_models").apply { mkdirs() }
        val destination = File(directory, "$hash.onnx")
        if (destination.exists() && destination.length() == size && sha256(destination) == hash) return destination
        // Write to a separate file; an interrupted first launch never publishes a partial model.
        val temporary = File(directory, "$hash.onnx.tmp")
        try {
            val key = FlutterInjector.instance().flutterLoader().getLookupKeyForAsset(asset)
            context.assets.open(key).use { input -> temporary.outputStream().use { input.copyTo(it) } }
            require(temporary.length() == size && sha256(temporary) == hash) { "Modelo ONNX corrupto" }
            if (destination.exists()) require(destination.delete()) { "No se pudo reemplazar cache corrupta" }
            require(temporary.renameTo(destination)) { "No se pudo publicar modelo local" }
            return destination
        } finally { temporary.delete() }
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { stream ->
            val buffer = ByteArray(65536)
            while (true) {
                val count = stream.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
    }

    private fun closeDetector() {
        segmentationSession?.close(); segmentationSession = null
        session?.close(); session = null; modelHash = null; activeSpec = null
    }

    private fun closeSession() {
        closeDetector()
        depthSession?.close(); depthSession = null; depthHash = null
        inputBuffer = null
    }

    fun destroy() {
        if (!destroyed.compareAndSet(false, true)) return
        channel.setMethodCallHandler(null)
        // A queued close runs after any active inference, never during session.run.
        worker.execute { closeSession() }
        worker.shutdown()
    }
}
