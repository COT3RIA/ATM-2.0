cmake_minimum_required(VERSION 3.22)
project(AudioToMidi VERSION 2.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# the MuScriptor tensors have long names; ggml and the engine must agree on this
add_compile_definitions(GGML_MAX_NAME=128)

# JUCE is downloaded automatically on the first configure (needs internet access once).
include(FetchContent)
FetchContent_Declare(JUCE
    GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
    GIT_TAG 8.0.4
    GIT_SHALLOW ON)
FetchContent_MakeAvailable(JUCE)

# ---------------- MuScriptor engine (ggml, CPU only) ----------------
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)                 # ggml is linked into a shared module (VST3): needs -fPIC
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)            # no -march=native: the build must run on other people's CPUs
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_METAL  OFF CACHE BOOL "" FORCE)
set(GGML_CUDA   OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "arm|ARM|aarch64" AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
    set(GGML_AVX2 ON CACHE BOOL "" FORCE)
    set(GGML_FMA  ON CACHE BOOL "" FORCE)
    set(GGML_F16C ON CACHE BOOL "" FORCE)
endif()
FetchContent_Declare(ggml
    GIT_REPOSITORY https://github.com/ggml-org/ggml.git
    GIT_TAG 9be313313c8ecb9488911bd64550190e3ed80f38)
FetchContent_Declare(pocketfft
    GIT_REPOSITORY https://github.com/mreineck/pocketfft.git
    GIT_TAG c90e55b3d529f8efa40ed01a20de22405f45fc65
    SOURCE_SUBDIR _header_only_no_cmake)
FetchContent_MakeAvailable(ggml pocketfft)

file(GLOB MU_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/engine/muscriptor/*.cpp)
add_library(muscriptor_core STATIC ${MU_SOURCES})
target_include_directories(muscriptor_core PUBLIC engine/muscriptor ${pocketfft_SOURCE_DIR})
target_link_libraries(muscriptor_core PUBLIC ggml)
set_target_properties(muscriptor_core PROPERTIES POSITION_INDEPENDENT_CODE TRUE)

set(ATM_ICON_ARGS "")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/assets/logo_icon.png")
    set(ATM_ICON_ARGS ICON_BIG "${CMAKE_CURRENT_SOURCE_DIR}/assets/logo_icon.png")
endif()

juce_add_plugin(AudioToMidi
    COMPANY_NAME "COTERIA"
    PRODUCT_NAME "ATM"
    FORMATS VST3 Standalone
    VST3_CATEGORIES Fx
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT TRUE
    IS_MIDI_EFFECT FALSE
    PLUGIN_MANUFACTURER_CODE Cotr
    PLUGIN_CODE A2Mi
    ${ATM_ICON_ARGS}                    # COTERIA logo as the icon of the standalone app (if uploaded)
    COPY_PLUGIN_AFTER_BUILD FALSE)      # set TRUE to auto-install into the system VST3 folder (may need admin rights)

# the ATM picture; also accepted if it was uploaded to the repository root by mistake
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/assets/atm_full.png")
    set(ATM_PICTURE assets/atm_full.png)
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/atm_full.png")
    set(ATM_PICTURE atm_full.png)
else()
    message(FATAL_ERROR "atm_full.png not found: it must be at assets/atm_full.png in the repository")
endif()
set(ATM_BINARY ${ATM_PICTURE})
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/assets/sfx_money_counter.wav")
    list(APPEND ATM_BINARY assets/sfx_money_counter.wav)    # the "ATM SFX" sound
    set(ATM_HAS_SFX 1)
else()
    set(ATM_HAS_SFX 0)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/assets/bg_default.jpg")
    list(APPEND ATM_BINARY assets/bg_default.jpg)           # the default background behind the ATM
    set(ATM_HAS_BG 1)
else()
    set(ATM_HAS_BG 0)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/assets/screen_idle.png")
    list(APPEND ATM_BINARY assets/screen_idle.png)          # the idle screen (drop audio here)
    set(ATM_HAS_IDLE 1)
else()
    set(ATM_HAS_IDLE 0)
endif()
juce_add_binary_data(AtmAssets SOURCES ${ATM_BINARY})
set_target_properties(AtmAssets PROPERTIES POSITION_INDEPENDENT_CODE TRUE)

target_sources(AudioToMidi PRIVATE
    PluginProcessor.cpp
    PluginProcessor.h
    PluginEditor.cpp
    PluginEditor.h
    PitchToMidi.h
    MuEngine.cpp
    MuEngine.h
    Lang.h)

# address of the small version file the plugin reads to tell the user about updates (fixed address, the same for every build; empty = no update check)
set(ATM_UPDATE_URL "https://raw.githubusercontent.com/COT3RIA/ATM/main/latest.json" CACHE STRING "URL of latest.json")
if(ATM_UPDATE_URL)
    target_compile_definitions(AudioToMidi PRIVATE ATM_UPDATE_URL="${ATM_UPDATE_URL}")
endif()

target_compile_definitions(AudioToMidi PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0
    JUCE_USE_MP3AUDIOFORMAT=1      # MP3 decoding
    JUCE_USE_FLAC=1                # FLAC decoding
    ATM_HAS_SFX=${ATM_HAS_SFX}
    ATM_HAS_BG=${ATM_HAS_BG}
    ATM_HAS_IDLE=${ATM_HAS_IDLE})

target_link_libraries(AudioToMidi
    PRIVATE
        AtmAssets
        muscriptor_core
        juce::juce_audio_utils
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags)
