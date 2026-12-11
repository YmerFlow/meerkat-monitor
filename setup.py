#!/usr/bin/env python

import os
from setuptools import setup, find_packages

here = os.path.abspath(os.path.dirname(__file__))
with open(os.path.join(here, "README.md"), encoding="utf-8") as f:
    long_description = f.read()

setup(name='meerkat-monitor',
      version='0.4.1',
      url='https://github.com/YmerFlow/meerkat-monitor',
      author='Benjamin Bloss',
      author_email='benjamin@blossgeo.com',
      description='Monitor CPU, RAM and GPU usage of a Python process between start and stop',
      long_description=long_description,
      long_description_content_type='text/markdown',
      # SPDX expression, written to the License-Expression metadata field (needs setuptools >= 77,
      # pinned in pyproject.toml). The old license= keyword only fills the free-text License field.
      license_expression='MIT',
      license_files=['LICENSE'],
      classifiers=[
          'Programming Language :: Python :: 3',
          'Topic :: System :: Monitoring',
      ],
      python_requires='>=3.9',
      install_requires=["psutil",
                        "numpy",
                        "pandas",
                        "matplotlib",
                        ],
      extras_require={'test': ["pytest"],
                      # GPU device statistics; PyTorch/JAX/Apple GPU monitoring needs no extra
                      'nvidia': ["nvidia-ml-py"],
                      'amd': ["amdsmi"],          # Linux x86-64 wheels only
                      },
      include_package_data=True,
      packages=find_packages(exclude=["tests", "tests.*"]),
      )
