import subprocess
import time
from pathlib import Path
import httpx


class InferenceEngine:
    def __init__(self, log_dir: str = "vllm_logs") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.loaded_models: dict[str, dict] = {}

    def load_model(
        self,
        model_name: str,
        port: int,
        host: str = "127.0.0.1",
        gpu_util: float = 0.45,
        max_len: int = 4096,
        enable_prefix_caching: bool = True,
        startup_timeout: int = 300,
    ) -> str:
        cmd = [
            "vllm", "serve", model_name,
            "--host", host,
            "--port", str(port),
            "--gpu-memory-utilization", str(gpu_util),
            "--max-model-len", str(max_len),
        ]
        if not enable_prefix_caching:
            cmd.append("--no-enable-prefix-caching")

        log_path = self.log_dir / f"vllm_{port}.log"
        log_file = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)

        health_url = f"http://{host}:{port}/health"
        deadline = time.time() + startup_timeout

        while time.time() < deadline:
            # Süreç çöktüyse boşuna bekleme, hemen hata ver
            if proc.poll() is not None:
                log_file.close()
                raise RuntimeError(
                    f"vLLM exited early (code={proc.returncode}). Check {log_path}"
                )
            try:
                response = httpx.get(health_url, timeout=2)
                if response.status_code == 200:
                    base_url = f"http://{host}:{port}/v1"
                    model_key = f"{model_name}:{port}"
                    self.loaded_models[model_key] = {
                        "model_name": model_name,
                        "port": port,
                        "url": base_url,
                        "proc": proc,
                        "log_file": log_file,
                    }
                    return base_url
            except httpx.RequestError:
                pass
            time.sleep(1)

        proc.terminate()
        log_file.close()
        raise RuntimeError(
            f"Failed to load {model_name} on port {port} within {startup_timeout}s. Check {log_path}"
        )

    def unload_model(self, model_key_or_name: str) -> None:
        info = self.loaded_models.pop(model_key_or_name, None)
        if not info:
            matched_keys = [
                k for k, v in self.loaded_models.items() if v.get("model_name") == model_key_or_name
            ]
            for k in matched_keys:
                self.unload_model(k)
            return
        proc: subprocess.Popen = info["proc"]
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        info["log_file"].close()

    def unload_all(self) -> None:
        for name in list(self.loaded_models.keys()):
            self.unload_model(name)