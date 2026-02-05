from setuptools import setup, find_packages

setup(
    name="pyopenfoam",
    version="0.1.0",
    description="OpenFOAM simulation tools with GPU acceleration, 3D visualization, and design optimization",
    author="Jeff Craighead",
    packages=find_packages(),
    include_package_data=True,
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24",
        "trimesh>=4.0",
        "pyvista>=0.43",
        "vtk>=9.3",
        "fastapi>=0.110",
        "uvicorn>=0.29",
        "python-multipart>=0.0.9",
        "websockets>=12.0",
        "scipy>=1.12",
        "pandas>=2.1",
        "matplotlib>=3.8",
        "jinja2>=3.1",
        "pydantic>=2.6",
        "aiofiles>=23.2",
    ],
    extras_require={
        "dev": ["pytest", "pytest-asyncio", "httpx", "ruff"],
        "optimization": ["scikit-optimize>=0.10", "optuna>=3.5"],
    },
    entry_points={
        "console_scripts": [
            "pyopenfoam=cli.main:main",
        ],
    },
)
