# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

cmake_minimum_required(VERSION 3.11.0 FATAL_ERROR)

project(TorchRec
        LANGUAGES CXX C)

find_package(Torch REQUIRED)

set(CMAKE_CXX_STANDARD 20)

include(FetchContent)

add_definitions("-D_GLIBCXX_USE_CXX11_ABI=0")

add_subdirectory(torchrec/csrc)
