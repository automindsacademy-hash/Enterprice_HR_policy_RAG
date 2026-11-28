from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

import psutil
from prometheus_client import (
    REGISTRY,
    Counter,
    Gauge,
    Histogram,
    start_http_server,
)

from rag.infrastructure.observability.config import ObservabilityConfig

logger = logging.getLogger(__name__)


def _get_or_create_counter(
    name: str, documentation: str, labelnames: tuple[str, ...] = ()
) -> Counter:
    if name in REGISTRY._names_to_collectors:
        return REGISTRY._names_to_collectors[name]  # type: ignore[return-value]
    return Counter(name, documentation, labelnames=labelnames)


def _get_or_create_histogram(
    name: str,
    documentation: str,
    labelnames: tuple[str, ...] = (),
    buckets: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
) -> Histogram:
    if name in REGISTRY._names_to_collectors:
        return REGISTRY._names_to_collectors[name]  # type: ignore[return-value]
    return Histogram(name, documentation, labelnames=labelnames, buckets=buckets)


def _get_or_create_gauge(
    name: str, documentation: str, labelnames: tuple[str, ...] = ()
) -> Gauge:
    if name in REGISTRY._names_to_collectors:
        return REGISTRY._names_to_collectors[name]  # type: ignore[return-value]
    return Gauge(name, documentation, labelnames=labelnames)


class PrometheusMetricsManager:
    """Reusable Prometheus metrics collector and HTTP exporter for Application & System Infrastructure metrics."""

    _instance: "PrometheusMetricsManager | None" = None
    _server_started: bool = False
    _collector_started: bool = False

    def __new__(cls, *args: Any, **kwargs: Any) -> "PrometheusMetricsManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, config: ObservabilityConfig | None = None) -> None:
        if getattr(self, "_initialized", False):
            return
        self.config = config or ObservabilityConfig()

        # ==================================================================
        # 1. Ingestion Metrics
        # ==================================================================
        self.ingestion_runs_total = _get_or_create_counter(
            "rag_ingestion_runs_total",
            "Total number of SharePoint ingestion pipeline executions",
            ("status",),
        )
        self.ingested_documents_total = _get_or_create_counter(
            "rag_ingested_documents_total",
            "Total number of documents processed by stage",
            ("stage",),
        )
        self.ingested_chunks_total = _get_or_create_counter(
            "rag_ingested_chunks_total",
            "Total number of KnowledgeChunks created and embedded",
        )
        self.ingestion_duration_seconds = _get_or_create_histogram(
            "rag_ingestion_duration_seconds",
            "Latency of SharePoint ingestion stages in seconds",
            ("stage",),
        )

        # ==================================================================
        # 2. RAG Query, Retrieval & LLM Generation Metrics
        # ==================================================================
        self.rag_queries_total = _get_or_create_counter(
            "rag_queries_total",
            "Total number of RAG search queries executed",
            ("status",),
        )
        self.rag_stage_duration_seconds = _get_or_create_histogram(
            "rag_stage_duration_seconds",
            "Latency of RAG stages (retrieval, augmentation, generation, end_to_end) in seconds",
            ("stage",),
        )
        self.retrieved_chunks_count = _get_or_create_histogram(
            "rag_retrieved_chunks_count",
            "Number of chunks retrieved per RAG query",
            buckets=(0, 1, 2, 3, 5, 10, 20),
        )
        self.active_requests = _get_or_create_gauge(
            "rag_active_operations",
            "Number of currently active RAG or ingestion operations",
            ("operation",),
        )

        # LLM Token Usage & Throughput Metrics
        self.llm_tokens_total = _get_or_create_counter(
            "rag_llm_tokens_total",
            "Total number of LLM tokens processed (prompt, completion, total)",
            ("token_type", "model"),
        )
        self.llm_requests_total = _get_or_create_counter(
            "rag_llm_requests_total",
            "Total number of LLM generation calls",
            ("model", "status"),
        )
        self.llm_tokens_per_second = _get_or_create_gauge(
            "rag_llm_tokens_per_second",
            "LLM generation token throughput (tokens per second) of the latest request",
        )
        self.last_query_latency_seconds: float = 0.0
        self.last_prompt_tokens: int = 0
        self.last_completion_tokens: int = 0
        self.last_total_tokens: int = 0
        self.last_tokens_per_sec: float = 0.0

        # ==================================================================
        # 3. System / Host Infrastructure Metrics
        #    (CPU Time, Available Memory, Disk Capacity, Network Traffic Received)
        # ==================================================================
        # CPU Time & Usage
        self.system_cpu_seconds_total = _get_or_create_gauge(
            "system_cpu_time_seconds_total",
            "Cumulative system CPU time in seconds by mode (user, system, idle)",
            ("mode",),
        )
        self.process_cpu_seconds_total = _get_or_create_gauge(
            "rag_process_cpu_time_seconds_total",
            "Cumulative RAG process CPU time in seconds (user + system)",
        )
        self.system_cpu_usage_percent = _get_or_create_gauge(
            "system_cpu_usage_percent",
            "Current system-wide CPU utilization percentage",
        )

        # Available & Total Memory
        self.system_memory_available_bytes = _get_or_create_gauge(
            "system_memory_available_bytes",
            "Available system RAM memory in bytes",
        )
        self.system_memory_total_bytes = _get_or_create_gauge(
            "system_memory_total_bytes",
            "Total physical system RAM memory in bytes",
        )
        self.system_memory_used_bytes = _get_or_create_gauge(
            "system_memory_used_bytes",
            "Used system RAM memory in bytes",
        )
        self.system_memory_usage_percent = _get_or_create_gauge(
            "system_memory_usage_percent",
            "System RAM memory usage percentage",
        )

        # Disk Capacity
        self.system_disk_capacity_total_bytes = _get_or_create_gauge(
            "system_disk_capacity_total_bytes",
            "Total disk capacity in bytes for the workspace volume",
        )
        self.system_disk_capacity_free_bytes = _get_or_create_gauge(
            "system_disk_capacity_free_bytes",
            "Free disk capacity in bytes for the workspace volume",
        )
        self.system_disk_capacity_used_bytes = _get_or_create_gauge(
            "system_disk_capacity_used_bytes",
            "Used disk capacity in bytes for the workspace volume",
        )
        self.system_disk_usage_percent = _get_or_create_gauge(
            "system_disk_usage_percent",
            "Disk capacity usage percentage for the workspace volume",
        )

        # Network Traffic Received (& Transmitted)
        self.system_network_receive_bytes_total = _get_or_create_gauge(
            "system_network_receive_bytes_total",
            "Total network traffic received in bytes across all interfaces",
        )
        self.system_network_transmit_bytes_total = _get_or_create_gauge(
            "system_network_transmit_bytes_total",
            "Total network traffic transmitted in bytes across all interfaces",
        )
        self.system_network_receive_packets_total = _get_or_create_gauge(
            "system_network_receive_packets_total",
            "Total network packets received across all interfaces",
        )

        # Collect an initial snapshot immediately
        self.collect_system_metrics()

        self._initialized = True

    def collect_system_metrics(self) -> dict[str, Any]:
        """Sample live CPU time, available memory, disk capacity, and network traffic received via psutil."""
        try:
            # 1. CPU Time (user, system, idle) & Process CPU time
            cpu_times = psutil.cpu_times()
            user_time = float(getattr(cpu_times, "user", 0.0))
            system_time = float(getattr(cpu_times, "system", 0.0))
            idle_time = float(getattr(cpu_times, "idle", 0.0))

            self.system_cpu_seconds_total.labels(mode="user").set(user_time)
            self.system_cpu_seconds_total.labels(mode="system").set(system_time)
            self.system_cpu_seconds_total.labels(mode="idle").set(idle_time)

            proc = psutil.Process(os.getpid())
            proc_times = proc.cpu_times()
            proc_cpu_total = float(proc_times.user + proc_times.system)
            self.process_cpu_seconds_total.set(proc_cpu_total)

            cpu_percent = float(psutil.cpu_percent(interval=None))
            self.system_cpu_usage_percent.set(cpu_percent)

            # 2. Available Memory
            vm = psutil.virtual_memory()
            self.system_memory_available_bytes.set(float(vm.available))
            self.system_memory_total_bytes.set(float(vm.total))
            self.system_memory_used_bytes.set(float(vm.used))
            self.system_memory_usage_percent.set(float(vm.percent))

            # 3. Disk Capacity (for current workspace drive/mount)
            disk_path = os.path.abspath(os.getcwd())
            du = psutil.disk_usage(disk_path)
            self.system_disk_capacity_total_bytes.set(float(du.total))
            self.system_disk_capacity_free_bytes.set(float(du.free))
            self.system_disk_capacity_used_bytes.set(float(du.used))
            self.system_disk_usage_percent.set(float(du.percent))

            # 4. Network Traffic Received
            net = psutil.net_io_counters()
            bytes_recv = float(net.bytes_recv) if net else 0.0
            bytes_sent = float(net.bytes_sent) if net else 0.0
            packets_recv = float(net.packets_recv) if net else 0.0

            self.system_network_receive_bytes_total.set(bytes_recv)
            self.system_network_transmit_bytes_total.set(bytes_sent)
            self.system_network_receive_packets_total.set(packets_recv)

            return {
                "cpu_user_seconds": user_time,
                "cpu_system_seconds": system_time,
                "process_cpu_seconds": proc_cpu_total,
                "cpu_percent": cpu_percent,
                "memory_available_bytes": vm.available,
                "memory_total_bytes": vm.total,
                "memory_percent": vm.percent,
                "disk_total_bytes": du.total,
                "disk_free_bytes": du.free,
                "disk_used_bytes": du.used,
                "disk_percent": du.percent,
                "network_receive_bytes_total": bytes_recv,
                "network_transmit_bytes_total": bytes_sent,
            }
        except Exception as exc:
            logger.debug("Error collecting system metrics: %s", exc)
            return {}

    def _start_system_metrics_collector(self, interval_seconds: float = 5.0) -> None:
        """Start a daemon background thread that refreshes CPU, Memory, Disk, and Network metrics every 5s."""
        if self._collector_started:
            return

        def _loop() -> None:
            while True:
                self.collect_system_metrics()
                time.sleep(interval_seconds)

        thread = threading.Thread(
            target=_loop,
            name="prometheus-system-metrics-collector",
            daemon=True,
        )
        thread.start()
        self._collector_started = True

    def start_metrics_server(self, port: int | None = None) -> bool:
        """Start background HTTP server exposing `/metrics` for Prometheus scraping and start system metrics sampler."""
        self._start_system_metrics_collector(interval_seconds=5.0)

        if not self.config.prometheus_enabled or self._server_started:
            return self._server_started

        target_port = port or self.config.prometheus_port
        try:
            start_http_server(target_port)
            self._server_started = True
            logger.info("Prometheus metrics HTTP server started on port %d (/metrics)", target_port)
        except OSError as exc:
            logger.debug("Prometheus port %d already bound or unavailable: %s", target_port, exc)
            self._server_started = True
        return self._server_started

    def record_llm_usage(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        generation_latency_seconds: float,
        model: str = "gpt-4o-mini",
    ) -> None:
        """Record LLM token counts (prompt, completion, total) and token throughput (tokens/sec) in Prometheus."""
        self.llm_tokens_total.labels(token_type="prompt", model=model).inc(prompt_tokens)
        self.llm_tokens_total.labels(token_type="completion", model=model).inc(completion_tokens)
        self.llm_tokens_total.labels(token_type="total", model=model).inc(total_tokens)
        self.llm_requests_total.labels(model=model, status="success").inc()

        tps = (
            round(completion_tokens / generation_latency_seconds, 2)
            if generation_latency_seconds > 0
            else 0.0
        )
        self.llm_tokens_per_second.set(tps)

        self.last_prompt_tokens = prompt_tokens
        self.last_completion_tokens = completion_tokens
        self.last_total_tokens = total_tokens
        self.last_query_latency_seconds = round(generation_latency_seconds, 4)
        self.last_tokens_per_sec = tps

    @contextmanager
    def track_rag_stage(self, stage: str) -> Iterator[None]:
        """Measure duration and active state of a RAG stage (`retrieval`, `augmentation`, `generation`, `end_to_end`)."""
        start_time = time.perf_counter()
        self.active_requests.labels(operation=f"rag_{stage}").inc()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start_time
            self.rag_stage_duration_seconds.labels(stage=stage).observe(elapsed)
            self.active_requests.labels(operation=f"rag_{stage}").dec()
            self.collect_system_metrics()

    @contextmanager
    def track_ingestion_stage(self, stage: str) -> Iterator[None]:
        """Measure duration and active state of an Ingestion pipeline stage (`stage1_raw`, `stage2_parse`, `stage3_chunk`, `total`)."""
        start_time = time.perf_counter()
        self.active_requests.labels(operation=f"ingestion_{stage}").inc()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start_time
            self.ingestion_duration_seconds.labels(stage=stage).observe(elapsed)
            self.active_requests.labels(operation=f"ingestion_{stage}").dec()
            self.collect_system_metrics()
