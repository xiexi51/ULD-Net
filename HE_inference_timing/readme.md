## Description
A brief description of using SEAL lib for running HE computation code.

## Installation

```bash
# Clone the repository
Download SEAL3.4.5 via https://github.com/microsoft/SEAL/releases/tag/v3.4.5

# Install dependencies
Compile and install SEAL following: https://github.com/microsoft/SEAL
```
# Compile Instruction

Add test.cpp to CMakeLists.txt of ./native/example directory

# Navigate to the project directory
add the test.cpp to ./native/example

## Usage

```bash
# Run the application
cd ./native/examples
cmake .
make
../bin/sealexamples

## License
This project is licensed under the MIT License.