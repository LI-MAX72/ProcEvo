import os

import yaml

class APIConfig:
    def __init__(self):
        self._config = self._init_config()
    
    def _init_config(self):
        with open("config/global.yaml", "r", encoding="utf-8") as config_file:
            global_config = yaml.safe_load(config_file)
        configured_keys = global_config.get("api_keys", {})
        key_config = {
            "openai":{
            "openai_api_key": os.environ.get("OPENAI_API_KEY") or configured_keys.get("openai_api_key") or None,
            "openai_base_url": os.environ.get("OPENAI_BASE_URL") or configured_keys.get("openai_base_url") or None,
            },
            "retry_times": global_config.get("max_retry_times", 10),
            "timeout_sec": global_config.get("openai_timeout_sec", 30),
            "weight_path": global_config.get("model_weight_path")
        }
        return key_config

    def get(self, provider: str) -> dict:
        return self._config.get(provider, {})
    
    def global_openai_client(self):
        from openai import OpenAI
        api_key = self._config.get("openai").get("openai_api_key", None)
        base_url = self._config.get("openai").get("openai_base_url", None)
        timeout_sec = self._config.get("timeout_sec", 30)
        return OpenAI(
            api_key=api_key or "not-configured",
            base_url=base_url,
            timeout=timeout_sec,
        )

api_config = APIConfig()
