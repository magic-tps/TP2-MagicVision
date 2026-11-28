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
    private var environment: OrtEnvironment? = null
    private var modelHash: String? = null
    // The serial worker owns this buffer until both graphs and the tensor close.
    private var inputBuffer: ByteBuffer? = null
    private var confidenceThreshold = 0.3f
    private val inputShape = longArrayOf(1, 3, 640, 640)
    private val outputShape = longArrayOf(1, 300, 6)
    private val depthOutputShape = longArrayOf(1, 1, 640, 640)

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
        val config = requireNotNull(call.argument<Map<String, Any>>("config"))
        val depthConfig = requireNotNull(call.argument<Map<String, Any>>("depth_config"))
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
        require(config["taxonomy"] == "magicvision-campus22-v1" &&
            (config["num_classes"] as? Number)?.toInt() == 22) { "Se requiere el modelo Campus22 completo" }
        val input = config["input"] as? Map<*, *> ?: error("Input ausente")
        val output = config["output"] as? Map<*, *> ?: error("Output ausente")
        require(input["name"] == "images" && output["name"] == "output0")
        require((input["shape"] as? List<*>)?.map { (it as Number).toLong() } == inputShape.toList())
        require((output["shape"] as? List<*>)?.map { (it as Number).toLong() } == outputShape.toList())
        if (session != null) {
            require(hash == modelHash) { "No cambiar modelo en una sesion activa" }
            require(requestedDepthHash == depthHash && depthSession != null)
            require(requestedConfidence == confidenceThreshold)
            return readiness()
        }
        val asset = requireNotNull(call.argument<String>("model_asset"))
        require(asset == "assets/models/best.onnx")
        val modelFile = cachedModel(asset, hash, (config["onnx_size_bytes"] as Number).toLong())
        val depthFile = cachedModel("assets/models/yolo26m-depth.onnx", requestedDepthHash,
            (depthConfig["onnx_size_bytes"] as Number).toLong())
        val env = OrtEnvironment.getEnvironment()
        env.setTelemetry(false)
        require(env.version == "1.23.2") { "Version ONNX Runtime incompatible" }
        environment = env
        val candidate = OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(4)
            options.setInterOpNumThreads(1)
            options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
            // CPU FP32 baseline. No NNAPI/QNN/GPU provider is implicitly enabled.
            env.createSession(modelFile.absolutePath, options)
        }
        var depthCandidate: OrtSession? = null
        try {
            require(candidate.inputNames == setOf("images") && candidate.outputNames == setOf("output0"))
            val inputInfo = candidate.inputInfo["images"]?.info as? TensorInfo
            val outputInfo = candidate.outputInfo["output0"]?.info as? TensorInfo
            require(inputInfo?.type == OnnxJavaType.FLOAT && inputInfo.shape.contentEquals(inputShape))
            require(outputInfo?.type == OnnxJavaType.FLOAT && outputInfo.shape.contentEquals(outputShape))
            val expectedLabels = config["labels"] as? List<*> ?: error("Etiquetas ausentes")
            val loader = FlutterInjector.instance().flutterLoader()
            val labels = context.assets.open(loader.getLookupKeyForAsset("assets/models/labels.txt"))
                .bufferedReader().use { it.readLines() }
            require(labels == expectedLabels && labels.size == 22)
            // Check the exported graph's own label metadata, not just the JSON.
            val metadataNames = candidate.metadata.customMetadata["names"] ?: error("ONNX sin clases")
            val graphLabels = Regex("['\"]([^'\"]+)['\"]").findAll(metadataNames).map { it.groupValues[1] }.toList()
            require(graphLabels == labels) { "Clases del grafo y labels.txt no coinciden" }
            val depth = OrtSession.SessionOptions().use { options ->
                options.setIntraOpNumThreads(4)
                options.setInterOpNumThreads(1)
                options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
                env.createSession(depthFile.absolutePath, options)
            }
            depthCandidate = depth
            require(depth.inputNames == setOf("images") && depth.outputNames == setOf("output0"))
            val depthInput = depth.inputInfo["images"]?.info as? TensorInfo
            val depthOutput = depth.outputInfo["output0"]?.info as? TensorInfo
            require(depthInput?.type == OnnxJavaType.FLOAT && depthInput.shape.contentEquals(inputShape))
            require(depthOutput?.type == OnnxJavaType.FLOAT && depthOutput.shape.contentEquals(depthOutputShape))
            require(depth.metadata.customMetadata["task"] == "depth")
            val warmupBytes = ByteBuffer.allocateDirect(1 * 3 * 640 * 640 * 4)
                .order(ByteOrder.nativeOrder())
            val warmupBuffer = warmupBytes.asFloatBuffer()
            OnnxTensor.createTensor(env, warmupBuffer, inputShape).use { tensor ->
                candidate.run(mapOf("images" to tensor)).use { values ->
                    require((values[0].info as TensorInfo).shape.contentEquals(outputShape))
                }
                depth.run(mapOf("images" to tensor)).use { values ->
                    require((values[0].info as TensorInfo).shape.contentEquals(depthOutputShape))
                }
            }
            session = candidate
            modelHash = hash
            confidenceThreshold = requestedConfidence
            depthSession = depth
            depthHash = requestedDepthHash
            inputBuffer = warmupBytes
            return readiness()
        } catch (error: Exception) {
            candidate.close()
            depthCandidate?.close()
            throw error
        }
    }

    private fun readiness(): Map<String, Any> = mapOf(
        "model_sha256" to requireNotNull(modelHash), "runtime" to "onnxruntime",
        "depth_model_sha256" to requireNotNull(depthHash),
        "depth_output_shape" to depthOutputShape.toList(),
        "runtime_version" to requireNotNull(environment).version,
        "execution_provider" to "CPUExecutionProvider",
        // Compiled providers are capabilities, not proof of device/model support.
        "available_providers" to OrtEnvironment.getAvailableProviders().map { it.toString() },
        "input_shape" to inputShape.toList(), "output_shape" to outputShape.toList())

    private fun infer(call: MethodCall): Map<String, Any> {
        val active = session ?: throw IllegalArgumentException("Modelo no inicializado")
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
                mutableMapOf<String, Any>("request_id" to requestId, "output" to serialized.array(),
                    "output_shape" to outputShape.toList(), "inference_ms" to inferenceMs)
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
                classId < 0f || classId >= 22f || classId != classId.toInt().toFloat() ||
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

    private fun closeSession() {
        session?.close(); session = null; modelHash = null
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
