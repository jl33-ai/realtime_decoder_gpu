from setuptools import setup, find_packages

setup(
    name='realtime_decoder_gpu',
    version='1.0.0',
    packages=find_packages(),
    install_requires=[
        'numpy',
        'mpi4py',
        'scipy',
        'ghostipy',
    ],
    extras_require={
        'gpu': ['cupy-cuda12x'],  # install cupy matching your CUDA version
    },
    python_requires='>=3.7',
)
