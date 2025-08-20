#!/usr/bin/env python3
"""
Setup script for Minesweeper AI - Unified Training System
"""

from setuptools import setup, find_packages
import os

def read_requirements():
    """Read requirements from requirements.txt"""
    requirements = []
    if os.path.exists('requirements.txt'):
        with open('requirements.txt', 'r', encoding='utf-8') as f:
            requirements = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    return requirements

def read_readme():
    """Read README.md for long description"""
    if os.path.exists('README.md'):
        with open('README.md', 'r', encoding='utf-8') as f:
            return f.read()
    return ""

setup(
    name="minesweeper-ai",
    version="1.0.0",
    description="Unified AI training system for Minesweeper with multiple algorithms",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    author="Minesweeper AI Team",
    author_email="",
    url="https://github.com/username/minesweeper-ai",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Games/Entertainment :: Puzzle Games",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "gpu": ["torch[cuda]"],
        "dev": ["pytest", "black", "flake8", "mypy"],
    },
    entry_points={
        "console_scripts": [
            "minesweeper-train=train:main",
            "minesweeper-gui=unified_gui:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.yml", "*.json", "*.md"],
    },
    data_files=[
        ("config", ["config.yaml"]),
        ("docs", [
            "docs/ADAPTIVE_TRAINING.md",
            "docs/PAFG_INTEGRATION.md",
            "docs/CRITICAL_FIXES.md",
            "docs/PROJECT_CLEANUP.md",
            "docs/FIXES_SUMMARY.md",
            "docs/COMPLETION_SUMMARY.md",
            "docs/UNIFICATION_PLAN.md",
        ]),
    ],
    keywords=[
        "minesweeper",
        "artificial intelligence",
        "machine learning", 
        "reinforcement learning",
        "deep q-network",
        "pattern analysis",
        "game ai",
        "pytorch",
        "neural networks",
        "adaptive learning",
        "collaborative learning",
    ],
    project_urls={
        "Bug Reports": "https://github.com/username/minesweeper-ai/issues",
        "Source": "https://github.com/username/minesweeper-ai",
        "Documentation": "https://github.com/username/minesweeper-ai/blob/main/README.md",
    },
) 