from typing import Any

from langchain_openai import ChatOpenAI
from pydantic import SecretStr
from contextual_bandit_dataset.core.settings import settings


class LLMProvider:
    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout: int = 120,
        max_retries: int = 3,
        max_tokens: int = 512,
        seed: int | None = None,
        response_format: dict[str, Any] | None = None,
        disable_thinking: bool = False,
        require_parameters: bool = False,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.strip() if isinstance(base_url, str) and base_url.strip() else None
        self.api_key = api_key
        if (
            self.api_key is None
            and self.base_url is not None
            and "openrouter.ai" in self.base_url.lower()
            and settings.OPENROUTER_API_KEY is not None
        ):
            self.api_key = settings.OPENROUTER_API_KEY.get_secret_value()
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self.seed = seed
        self.response_format = response_format
        self.disable_thinking = disable_thinking
        self.require_parameters = require_parameters
        self.validate_config()

    @property
    def is_openrouter(self) -> bool:
        if self.base_url is None:
            return False
        return "openrouter.ai" in self.base_url.lower() or self.api_key is not None

    @property
    def is_vllm(self) -> bool:
        return self.base_url is not None and not self.is_openrouter

    @property
    def is_gemini(self) -> bool:
        return self.base_url is None and "gemini" in self.model_name.lower()

    def validate_config(self) -> None:
        if not self.model_name:
            raise ValueError("model_name must be provided.")
        if self.is_openrouter and not self.api_key:
            raise ValueError("OPENROUTER_API_KEY (or api_key) must be set when using OpenRouter.")
        if not (0.0 <= self.temperature <= 2.0):
            raise ValueError("temperature must be between 0.0 and 2.0.")
        if not (0 <= self.max_retries <= 10):
            raise ValueError("max_retries must be between 0 and 10.")
        if not (1 <= self.max_tokens <= 8192):
            raise ValueError("max_tokens must be between 1 and 8192.")

    def get_llm(self) -> Any:
        # 1) OpenRouter
        if self.is_openrouter:
            extra_body: dict[str, Any] = {}
            if self.require_parameters:
                extra_body["provider"] = {"require_parameters": True}
            if self.disable_thinking:
                extra_body["reasoning"] = {"enabled": False}

            llm = ChatOpenAI(
                model=self.model_name,
                base_url=self.base_url,
                api_key=SecretStr(self.api_key or "EMPTY"),
                temperature=self.temperature,
                max_completion_tokens=self.max_tokens,
                timeout=self.timeout,
                max_retries=self.max_retries,
                extra_body=extra_body or None,
            )
            bind_kwargs: dict[str, Any] = {}
            if self.response_format is not None:
                bind_kwargs["response_format"] = self.response_format
            if self.seed is not None:
                bind_kwargs["seed"] = self.seed
            return llm.bind(**bind_kwargs) if bind_kwargs else llm
        # 2) vLLM / OpenAI-uyumlu yerel sunucu
        if self.is_vllm:
            extra_body: dict[str, Any] = {}
            if self.disable_thinking:
                extra_body["chat_template_kwargs"] = {"enable_thinking": False}

            llm = ChatOpenAI(
                model=self.model_name,
                base_url=self.base_url,
                api_key=SecretStr("EMPTY"),
                temperature=self.temperature,
                max_completion_tokens=self.max_tokens,
                timeout=self.timeout,
                max_retries=self.max_retries,
                extra_body=extra_body or None,
            )
            bind_kwargs: dict[str, Any] = {}
            if self.response_format is not None:
                bind_kwargs["response_format"] = self.response_format
            if self.seed is not None:
                bind_kwargs["seed"] = self.seed
            return llm.bind(**bind_kwargs) if bind_kwargs else llm

        # 2) Google Gemini
        if self.is_gemini:
            from langchain_google_genai import ChatGoogleGenerativeAI
            key = self.api_key or (
                settings.GEMINI_API_KEY.get_secret_value() if settings.GEMINI_API_KEY else None
            )
            if not key:
                raise ValueError("GEMINI_API_KEY / GOOGLE_API_KEY must be set for Gemini models.")

            kwargs: dict[str, Any] = {
                "model": self.model_name,
                "max_output_tokens": self.max_tokens,
                "google_api_key": key,
                "timeout": self.timeout,
                "temperature": self.temperature,
            }
            return ChatGoogleGenerativeAI(**kwargs)

        # 3) OpenAI bulut API
        key = self.api_key or (
            settings.OPENAI_API_KEY.get_secret_value() if settings.OPENAI_API_KEY else None
        )
        if not key:
            raise ValueError("api_key (or OPENAI_API_KEY) must be provided when base_url is not set.")
        return ChatOpenAI(
            model=self.model_name,
            api_key=SecretStr(key),
            temperature=self.temperature,
            max_completion_tokens=self.max_tokens,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )