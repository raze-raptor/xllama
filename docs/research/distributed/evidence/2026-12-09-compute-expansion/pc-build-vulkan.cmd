call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
cmake -S "C:\Users\matt\Projects\xllama-rpc\llama.cpp" -B "C:\Users\matt\Projects\tools\llama-vulkan-build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_RPC=ON -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_HTML=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_TESTS=OFF -DVulkan_INCLUDE_DIR="C:\Users\matt\Projects\tools\vulkan-headers\Vulkan-Headers-1.4.341\include" -DVulkan_LIBRARY="C:\Users\matt\Projects\tools\vulkan-headers\lib\vulkan-1.lib" -DCMAKE_CXX_FLAGS="/IC:/Users/matt/Projects/tools/vulkan-headers/spirv-install/include" -DCMAKE_PREFIX_PATH="C:\Users\matt\Projects\tools\vulkan-headers\spirv-install" -DVulkan_GLSLC_EXECUTABLE="C:\Android\ndk\28.2.13676358\shader-tools\windows-x86_64\glslc.exe" > "C:\Users\matt\Projects\tools\llama-vulkan-build.log" 2>&1 || exit /b 1
cmake --build "C:\Users\matt\Projects\tools\llama-vulkan-build" --target ggml-rpc-server llama-server llama-bench -j 4 >> "C:\Users\matt\Projects\tools\llama-vulkan-build.log" 2>&1
echo BUILD_EXIT=%ERRORLEVEL% >> "C:\Users\matt\Projects\tools\llama-vulkan-build.log"


