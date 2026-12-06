"""Tests for the self-learning AI agents project structure."""

import os
import sys
import pytest

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_import_mem0():
    """Mem0 library should be importable."""
    import mem0
    assert mem0 is not None


def test_import_memory_client():
    """MemoryClient should be importable."""
    from mem0 import MemoryClient
    assert MemoryClient is not None


def test_import_memory():
    """Memory should be importable."""
    from mem0 import Memory
    assert Memory is not None


def test_cloud_module_compiles():
    """Cloud agent module should compile."""
    import py_compile
    py_compile.compile("cloud/self_learning_agent_cloud.py", doraise=True)


def test_oss_module_compiles():
    """OSS agent module should compile."""
    import py_compile
    py_compile.compile("oss/self_learning_agent_oss.py", doraise=True)


def test_main_module_compiles():
    """Main module should compile."""
    import py_compile
    py_compile.compile("main.py", doraise=True)


def test_env_example_exists():
    """Environment example file should exist."""
    assert os.path.exists(".env.example")


def test_requirements_exists():
    """Requirements file should exist."""
    assert os.path.exists("requirements.txt")


def test_docker_compose_exists():
    """Docker compose file should exist."""
    assert os.path.exists("docker-compose.yml")