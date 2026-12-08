"""Outbound URL validation and DNS-rebinding-safe HTTP transport for SSRF defense."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from typing import Iterable
from urllib.parse import urlparse

import httpcore
import httpx

from api.constants import BLOCK_PRIVATE_OUTBOUND_URLS, DEPLOYMENT_MODE

_BLOCKED_IP_NETWORKS = (
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),  # CGNAT / shared address space
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),  # Link-local & cloud IMDS
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("224.0.0.0/4"),
    ipaddress.ip_network("240.0.0.0/4"),
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("ff00::/8"),
)

_INTERNAL_HOST_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".svc",
    ".cluster.local",
    ".svc.cluster.local",
)


def is_ssrf_protection_enabled() -> bool:
    """Return True when private/internal outbound destinations must be blocked."""
    return DEPLOYMENT_MODE != "oss" or bool(BLOCK_PRIVATE_OUTBOUND_URLS)


def _mode_suffix() -> str:
    return " in SaaS mode" if DEPLOYMENT_MODE != "oss" else ""


def _parse_ip_literal(
    host: str,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    stripped = host.strip().strip("[]").split("%", 1)[0]
    try:
        return ipaddress.ip_address(stripped)
    except ValueError:
        return None


def _is_blocked_saas_service_ip(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or any(ip in net for net in _BLOCKED_IP_NETWORKS)
    )


def _validate_hostname_syntax(hostname: str, *, field_name: str) -> str:
    normalized = hostname.strip().strip("[]").lower().rstrip(".")
    if not normalized:
        raise ValueError(f"{field_name} must include a valid hostname")
    if normalized == "localhost" or normalized.endswith(".localhost"):
        raise ValueError(f"{field_name} cannot point to localhost{_mode_suffix()}")

    ip_literal = _parse_ip_literal(normalized)
    if ip_literal is not None:
        return normalized

    if "." not in normalized or normalized.endswith(_INTERNAL_HOST_SUFFIXES):
        raise ValueError(
            f"{field_name} cannot point to an internal hostname{_mode_suffix()}"
        )
    return normalized


def _resolve_hostname_ips(
    hostname: str, port: int | None
) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    ip_literal = _parse_ip_literal(hostname)
    if ip_literal is not None:
        return [ip_literal]

    try:
        addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise ValueError("Could not resolve service URL hostname") from e

    ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for addr_info in addr_infos:
        ip_str = str(addr_info[4][0]).split("%", 1)[0]
        ips.append(ipaddress.ip_address(ip_str))

    if not ips:
        raise ValueError("Could not resolve service URL hostname")
    return ips


async def _aresolve_hostname_ips(
    hostname: str, port: int | None
) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    ip_literal = _parse_ip_literal(hostname)
    if ip_literal is not None:
        return [ip_literal]

    try:
        loop = asyncio.get_running_loop()
        addr_infos = await loop.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise ValueError("Could not resolve service URL hostname") from e

    ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for addr_info in addr_infos:
        ip_str = str(addr_info[4][0]).split("%", 1)[0]
        ips.append(ipaddress.ip_address(ip_str))

    if not ips:
        raise ValueError("Could not resolve service URL hostname")
    return ips


def validate_user_configured_service_url(
    url: str,
    *,
    field_name: str,
    allowed_schemes: Iterable[str] = ("http", "https", "ws", "wss"),
    enforce: bool | None = None,
) -> None:
    """Restrict user-configured service URLs against private/internal targets.

    Always rejects control characters in URLs. Private/internal host and IP
    enforcement is enabled in non-OSS (SaaS) deployments and whenever
    ``BLOCK_PRIVATE_OUTBOUND_URLS`` (or ``DOGRAH_BLOCK_INTERNAL_SSRF``) is
    enabled, or when *enforce* is explicitly ``True``.
    """
    if not isinstance(url, str) or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise ValueError(f"{field_name} contains invalid control characters")

    should_enforce = is_ssrf_protection_enabled() if enforce is None else enforce
    if not should_enforce:
        return

    parsed = urlparse(url)
    schemes = set(allowed_schemes)
    if parsed.scheme.lower() not in schemes or not parsed.hostname:
        raise ValueError(f"{field_name} must be an http, https, ws, or wss URL")

    hostname = _validate_hostname_syntax(parsed.hostname, field_name=field_name)

    for ip in _resolve_hostname_ips(hostname, parsed.port):
        if _is_blocked_saas_service_ip(ip):
            raise ValueError(
                f"{field_name} must resolve to a public IP address{_mode_suffix()}"
            )


class SSRFProtectedNetworkBackend(httpcore.AnyIOBackend):
    """AnyIO network backend that pins TCP connections to validated public IPs.

    Resolving DNS once inside ``connect_tcp`` and dialing the validated IP
    literal prevents DNS-rebinding TOCTOU races between URL validation and
    socket connection while keeping TLS SNI/certificate verification intact
    against the original hostname.
    """

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options=None,
    ):
        try:
            normalized = _validate_hostname_syntax(host, field_name="url")
            resolved_ips = await _aresolve_hostname_ips(normalized, port)
            for ip in resolved_ips:
                if _is_blocked_saas_service_ip(ip):
                    raise ValueError(
                        f"url must resolve to a public IP address{_mode_suffix()}"
                    )
        except ValueError as exc:
            raise httpcore.ConnectError(str(exc)) from exc

        return await super().connect_tcp(
            host=str(resolved_ips[0]),
            port=port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )


class SSRFProtectedAsyncTransport(httpx.AsyncHTTPTransport):
    """httpx AsyncHTTPTransport that enforces SSRF checks per hop and pins DNS."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("trust_env", False)
        super().__init__(**kwargs)
        if hasattr(self._pool, "_network_backend"):
            self._pool._network_backend = SSRFProtectedNetworkBackend()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        try:
            if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
                raise ValueError("url contains invalid control characters")
            parsed = urlparse(url)
            if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
                raise ValueError("url must be an http or https URL")
            normalized = _validate_hostname_syntax(parsed.hostname, field_name="url")
            ip_literal = _parse_ip_literal(normalized)
            if ip_literal is not None and _is_blocked_saas_service_ip(ip_literal):
                raise ValueError(
                    f"url must resolve to a public IP address{_mode_suffix()}"
                )
        except ValueError as exc:
            raise httpx.ConnectError(str(exc), request=request) from exc
        return await super().handle_async_request(request)


def create_ssrf_protected_transport() -> SSRFProtectedAsyncTransport:
    """Create a DNS-rebinding-safe httpx async transport."""
    return SSRFProtectedAsyncTransport()
