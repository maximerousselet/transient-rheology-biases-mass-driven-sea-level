"""
To install via pip install -e . in the root of the repository. This will make the package available
in the current environment.
"""

from setuptools import find_packages, setup

setup(
    name="symbolic_base_models",
    packages=find_packages(include=["symbolic_base_models", "symbolic_base_models.*"]),
    package_dir={"": "."},
    version="0.0.1",
    description="Symbolic models and numerical utilities for scientific computing.",
    author="Maxime Rousselet",
    python_requires=">=3.12",
    install_requires=["numpy", "pydantic>=2", "scipy", "sympy"],
)
