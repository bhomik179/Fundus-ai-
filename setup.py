from setuptools import setup, find_packages

setup(
    name="fundus_ai",
    version="1.0.0",
    description="Production-grade PyTorch Retinal Disease Classification Framework",
    author="FundusAI Team",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.2.0",
        "Pillow>=9.5.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "tqdm>=4.65.0",
        "python-dotenv>=1.0.0",
    ],
)
