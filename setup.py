from setuptools import setup, find_packages

setup(
    name="roboqa",
    version="0.1.0",
    description="AI Agent for Manufacturing Quality Inspection",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="Shahrukh",
    url="https://github.com/YOUR_USERNAME/roboqa",
    packages=find_packages(),
    python_requires=">=3.10",
    entry_points={
        "console_scripts": [
            "roboqa=roboqa.run:main",
            "roboqa-demo=roboqa.demo:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Manufacturing",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
