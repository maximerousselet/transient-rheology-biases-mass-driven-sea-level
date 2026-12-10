"""
To install via pip install -e . in the root of the repository. This will make the ALNA package
available in the current environment.
"""

from setuptools import find_packages, setup

setup(
    name="alna",
    packages=find_packages(include=["alna", "alna.*"]),
    package_dir={"": "."},
    version="0.0.1",
    description="Anelastic Love Number Algorithm",
    author="Maxime Rousselet",
    python_requires=">=3.12",
    install_requires=[
        "symbolic_base_models",
        "matplotlib",
        "numpy",
        "pandas",
        "pydantic>=2",
        "scipy",
        "sympy",
    ],
)
