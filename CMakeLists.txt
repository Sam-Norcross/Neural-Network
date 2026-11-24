cmake_minimum_required(VERSION 3.25)
project(NeuralNetwork)

set(CMAKE_CXX_STANDARD 23)


include(FetchContent)
FetchContent_Declare(
        json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG v3.12.0
)
FetchContent_MakeAvailable(json)

 find_package(OpenMP REQUIRED)
#find_package(OpenMP REQUIRED COMPONENTS CXX)


add_executable(NeuralNetwork main.cpp
        MatrixException.h
        Matrix.h
        Dual.h
        Dataset.h
        DatasetException.h
        NeuralNetwork.h
        Layer.h
        NeuralNetworkException.h
        LayerException.h)

add_subdirectory(Tests)
set(CMAKE_CXX_FLAGS "-O3 -DNDEBUG")



target_link_libraries(NeuralNetwork PRIVATE nlohmann_json::nlohmann_json)
target_link_libraries(NeuralNetwork PRIVATE OpenMP::OpenMP_CXX)


# To configure OpenMP with CLion (if using Mac, CLang, homebrew, and libomp):
# --edit each CMake profile (CLion -> settings -> CMake) and add "-DCMAKE_PREFIX_PATH=<path>" to the options, where
#    <path> can be obtained by running "brew --prefix libomp" in the terminal
# --update the run configuration to set "OMP_NUM_THREADS=<num>" as an environment variable (<num> is the number of
#    threads). This can also be set as a default in the configuration templates
