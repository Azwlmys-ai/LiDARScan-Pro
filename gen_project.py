#!/usr/bin/env python3
"""Generate LiDARScan.xcodeproj/project.pbxproj (minimal iOS SwiftUI app, Xcode 27)."""
import hashlib
import os

OUT_DIR = os.path.expanduser("~/workspace/goals/iphone-lidar-point-cloud-scanner/files/LiDARScan-v1/LiDARScan.xcodeproj")
os.makedirs(OUT_DIR, exist_ok=True)

def uid(seed: str) -> str:
    return hashlib.sha256(seed.encode()).hexdigest()[:24].upper()

SOURCES = [
    "LiDARScanApp.swift",
    "ContentView.swift",
    "ScannerView.swift",
    "MeshStore.swift",
    "Exporters.swift",
    "ColorSampler.swift",
    "TrajectoryStore.swift",
    "RoutePlanner.swift",
    "PhotoMatchView.swift",
    "ModelViewer.swift",
    "PanoramaCapture.swift",
    "PanoramaViewer.swift",
]

# ---- IDs ----
proj = uid("project")
target = uid("target:LiDARScan")
product_ref = uid("product:LiDARScan.app")
main_group = uid("group:main")
sources_group = uid("group:Sources")
products_group = uid("group:Products")
sources_phase = uid("phase:sources")
frameworks_phase = uid("phase:frameworks")
resources_phase = uid("phase:resources")
target_config_list = uid("configlist:target")
project_config_list = uid("configlist:project")
target_debug = uid("config:target:Debug")
target_release = uid("config:target:Release")
project_debug = uid("config:project:Debug")
project_release = uid("config:project:Release")
assets_buildfile = uid("buildfile:Assets.xcassets")
assets_ref = uid("fileref:Assets.xcassets")
# YOLO11n-seg 试识别模型（2026-12-12）：Ultralytics 官方 v8.3.0 预导出
# INT8，原名 yolo11n-seg.mlpackage，工程内改稳定名 YOLO11nSeg.mlpackage
# （核验记录在 hidden_files/yolo-model/YOLO11n-seg-CoreML-核验说明.md；
# AGPL-3.0，个人试识别，闭源发布前须先定许可证）。放 Compile Sources：
# Xcode 编译期把 .mlpackage 编成 .mlmodelc 进 App 包；运行时双查找
# （先 .mlmodelc 后 .mlpackage），装机须查 .app 产物确认。
MODEL = "YOLO11nSeg.mlpackage"
model_buildfile = uid("buildfile:" + MODEL)
model_ref = uid("fileref:" + MODEL)

build_files = {}
file_refs = {}
for s in SOURCES:
    build_files[s] = uid("buildfile:" + s)
    file_refs[s] = uid("fileref:" + s)

lines = []
def w(s=""):
    lines.append(s)

w("// !$*UTF8*$!")
w("{")
w("\tarchiveVersion = 1;")
w("\tclasses = {")
w("\t};")
w("\tobjectVersion = 56;")
w("\tobjects = {")

# PBXBuildFile
w("/* Begin PBXBuildFile section */")
w(f"\t\t{assets_buildfile} /* Assets.xcassets in Resources */ = {{isa = PBXBuildFile; fileRef = {assets_ref} /* Assets.xcassets */; }};")
for s in SOURCES:
    w(f"\t\t{build_files[s]} /* {s} in Sources */ = {{isa = PBXBuildFile; fileRef = {file_refs[s]} /* {s} */; }};")
w(f"\t\t{model_buildfile} /* {MODEL} in Sources */ = {{isa = PBXBuildFile; fileRef = {model_ref} /* {MODEL} */; }};")
w("/* End PBXBuildFile section */")
w("")

# PBXFileReference
w("/* Begin PBXFileReference section */")
w(f"\t\t{assets_ref} /* Assets.xcassets */ = {{isa = PBXFileReference; lastKnownFileType = folder.assetcatalog; path = Assets.xcassets; sourceTree = \"<group>\"; }};")
for s in SOURCES:
    w(f"\t\t{file_refs[s]} /* {s} */ = {{isa = PBXFileReference; lastKnownFileType = sourcecode.swift; path = {s}; sourceTree = \"<group>\"; }};")
w(f"\t\t{model_ref} /* {MODEL} */ = {{isa = PBXFileReference; lastKnownFileType = folder.mlpackage; path = {MODEL}; sourceTree = \"<group>\"; }};")
w(f"\t\t{product_ref} /* LiDARScan.app */ = {{isa = PBXFileReference; explicitFileType = wrapper.application; includeInIndex = 0; path = LiDARScan.app; sourceTree = BUILT_PRODUCTS_DIR; }};")
w("/* End PBXFileReference section */")
w("")

# PBXFrameworksBuildPhase
w("/* Begin PBXFrameworksBuildPhase section */")
w(f"\t\t{frameworks_phase} /* Frameworks */ = {{")
w("\t\t\tisa = PBXFrameworksBuildPhase;")
w("\t\t\tbuildActionMask = 2147483647;")
w("\t\t\tfiles = (")
w("\t\t\t);")
w("\t\t\trunOnlyForDeploymentPostprocessing = 0;")
w("\t\t};")
w("/* End PBXFrameworksBuildPhase section */")
w("")

# PBXGroup
w("/* Begin PBXGroup section */")
w(f"\t\t{main_group} = {{")
w("\t\t\tisa = PBXGroup;")
w("\t\t\tchildren = (")
w(f"\t\t\t\t{sources_group} /* Sources */,")
w(f"\t\t\t\t{assets_ref} /* Assets.xcassets */,")
w(f"\t\t\t\t{model_ref} /* {MODEL} */,")
w(f"\t\t\t\t{products_group} /* Products */,")
w("\t\t\t);")
w("\t\t\tsourceTree = \"<group>\";")
w("\t\t};")
w(f"\t\t{products_group} /* Products */ = {{")
w("\t\t\tisa = PBXGroup;")
w("\t\t\tchildren = (")
w(f"\t\t\t\t{product_ref} /* LiDARScan.app */,")
w("\t\t\t);")
w("\t\t\tname = Products;")
w("\t\t\tsourceTree = \"<group>\";")
w("\t\t};")
w(f"\t\t{sources_group} /* Sources */ = {{")
w("\t\t\tisa = PBXGroup;")
w("\t\t\tchildren = (")
for s in SOURCES:
    w(f"\t\t\t\t{file_refs[s]} /* {s} */,")
w("\t\t\t);")
w("\t\t\tpath = Sources;")
w("\t\t\tsourceTree = \"<group>\";")
w("\t\t};")
w("/* End PBXGroup section */")
w("")

# PBXNativeTarget
w("/* Begin PBXNativeTarget section */")
w(f"\t\t{target} /* LiDARScan */ = {{")
w("\t\t\tisa = PBXNativeTarget;")
w("\t\t\tbuildConfigurationList = " + target_config_list + " /* Build configuration list for PBXNativeTarget \"LiDARScan\" */;")
w("\t\t\tbuildPhases = (")
w(f"\t\t\t\t{sources_phase} /* Sources */,")
w(f"\t\t\t\t{frameworks_phase} /* Frameworks */,")
w(f"\t\t\t\t{resources_phase} /* Resources */,")
w("\t\t\t);")
w("\t\t\tbuildRules = (")
w("\t\t\t);")
w("\t\t\tdependencies = (")
w("\t\t\t);")
w("\t\t\tname = LiDARScan;")
w("\t\t\tproductName = LiDARScan;")
w(f"\t\t\tproductReference = {product_ref} /* LiDARScan.app */;")
w("\t\t\tproductType = \"com.apple.product-type.application\";")
w("\t\t};")
w("/* End PBXNativeTarget section */")
w("")

# PBXProject
w("/* Begin PBXProject section */")
w(f"\t\t{proj} /* Project object */ = {{")
w("\t\t\tisa = PBXProject;")
w("\t\t\tattributes = {")
w("\t\t\t\tBuildIndependentTargetsInParallel = 1;")
w("\t\t\t\tLastUpgradeCheck = 2700;")
w("\t\t\t\tTargetAttributes = {")
w(f"\t\t\t\t\t{target} = {{")
w("\t\t\t\t\t\tCreatedOnToolsVersion = 27.2;")
w("\t\t\t\t\t};")
w("\t\t\t\t};")
w("\t\t\t};")
w("\t\t\tbuildConfigurationList = " + project_config_list + " /* Build configuration list for PBXProject \"LiDARScan\" */;")
w("\t\t\tcompatibilityVersion = \"Xcode 14.0\";")
w("\t\t\tdevelopmentRegion = en;")
w("\t\t\thasScannedForEncodings = 0;")
w("\t\t\tknownRegions = (")
w("\t\t\t\ten,")
w("\t\t\t\tBase,")
w("\t\t\t);")
w(f"\t\t\tmainGroup = {main_group};")
w(f"\t\t\tproductRefGroup = {products_group} /* Products */;")
w("\t\t\tprojectDirPath = \"\";")
w("\t\t\tprojectRoot = \"\";")
w("\t\t\ttargets = (")
w(f"\t\t\t\t{target} /* LiDARScan */,")
w("\t\t\t);")
w("\t\t};")
w("/* End PBXProject section */")
w("")

# PBXResourcesBuildPhase
w("/* Begin PBXResourcesBuildPhase section */")
w(f"\t\t{resources_phase} /* Resources */ = {{")
w("\t\t\tisa = PBXResourcesBuildPhase;")
w("\t\t\tbuildActionMask = 2147483647;")
w("\t\t\tfiles = (")
w(f"\t\t\t\t{assets_buildfile} /* Assets.xcassets in Resources */,")
w("\t\t\t);")
w("\t\t\trunOnlyForDeploymentPostprocessing = 0;")
w("\t\t};")
w("/* End PBXResourcesBuildPhase section */")
w("")

# PBXSourcesBuildPhase
w("/* Begin PBXSourcesBuildPhase section */")
w(f"\t\t{sources_phase} /* Sources */ = {{")
w("\t\t\tisa = PBXSourcesBuildPhase;")
w("\t\t\tbuildActionMask = 2147483647;")
w("\t\t\tfiles = (")
for s in SOURCES:
    w(f"\t\t\t\t{build_files[s]} /* {s} in Sources */,")
w(f"\t\t\t\t{model_buildfile} /* {MODEL} in Sources */,")
w("\t\t\t);")
w("\t\t\trunOnlyForDeploymentPostprocessing = 0;")
w("\t\t};")
w("/* End PBXSourcesBuildPhase section */")
w("")

# XCBuildConfiguration
def config_block(cid, name, settings):
    w(f"\t\t{cid} /* {name} */ = {{")
    w("\t\t\tisa = XCBuildConfiguration;")
    w("\t\t\tbuildSettings = {")
    for k, v in settings:
        w(f"\t\t\t\t{k} = {v};")
    w("\t\t\t};")
    w(f"\t\t\tname = {name};")
    w("\t\t};")

w("/* Begin XCBuildConfiguration section */")
config_block(project_debug, "Debug", [
    ("ALWAYS_SEARCH_USER_PATHS", "NO"),
    ("CLANG_ANALYZER_NONNULL", "YES"),
    ("CLANG_ANALYZER_NUMBER_OBJECT_CONVERSION", "YES_AGGRESSIVE"),
    ("CLANG_CXX_LANGUAGE_STANDARD", '"gnu++20"'),
    ("CLANG_ENABLE_MODULES", "YES"),
    ("CLANG_ENABLE_OBJC_ARC", "YES"),
    ("CLANG_WARN_DOCUMENTATION_COMMENTS", "YES"),
    ("CLANG_WARN_QUOTED_INCLUDE_IN_FRAMEWORK_HEADER", "YES"),
    ("CLANG_WARN_UNGUARDED_AVAILABILITY", "YES_AGGRESSIVE"),
    ("COPY_PHASE_STRIP", "NO"),
    ("DEBUG_INFORMATION_FORMAT", "dwarf"),
    ("ENABLE_STRICT_OBJC_MSGSEND", "YES"),
    ("ENABLE_TESTABILITY", "YES"),
    ("GCC_C_LANGUAGE_STANDARD", "gnu17"),
    ("GCC_DYNAMIC_NO_PIC", "NO"),
    ("GCC_NO_COMMON_BLOCKS", "YES"),
    ("GCC_OPTIMIZATION_LEVEL", "0"),
    ("GCC_PREPROCESSOR_DEFINITIONS", '(\n\t\t\t\t\t"DEBUG=1",\n\t\t\t\t\t"$(inherited)",\n\t\t\t\t)'),
    ("GCC_WARN_64_TO_32_BIT_CONVERSION", "YES"),
    ("GCC_WARN_ABOUT_RETURN_TYPE", "YES_ERROR"),
    ("GCC_WARN_UNDECLARED_SELECTOR", "YES"),
    ("GCC_WARN_UNINITIALIZED_AUTOS", "YES_AGGRESSIVE"),
    ("GCC_WARN_UNUSED_FUNCTION", "YES"),
    ("GCC_WARN_UNUSED_VARIABLE", "YES"),
    ("IPHONEOS_DEPLOYMENT_TARGET", "17.0"),
    ("LOCALIZATION_PREFS_TEST", "YES"),
    ("MTL_ENABLE_DEBUG_INFO", "INCLUDE_SOURCE"),
    ("MTL_FAST_MATH", "YES"),
    ("ONLY_ACTIVE_ARCH", "YES"),
    ("SDKROOT", "iphoneos"),
    ("SWIFT_ACTIVE_COMPILATION_CONDITIONS", "DEBUG"),
    ("SWIFT_OPTIMIZATION_LEVEL", '"-Onone"'),
])
config_block(project_release, "Release", [
    ("ALWAYS_SEARCH_USER_PATHS", "NO"),
    ("CLANG_ANALYZER_NONNULL", "YES"),
    ("CLANG_ANALYZER_NUMBER_OBJECT_CONVERSION", "YES_AGGRESSIVE"),
    ("CLANG_CXX_LANGUAGE_STANDARD", '"gnu++20"'),
    ("CLANG_ENABLE_MODULES", "YES"),
    ("CLANG_ENABLE_OBJC_ARC", "YES"),
    ("CLANG_WARN_DOCUMENTATION_COMMENTS", "YES"),
    ("CLANG_WARN_QUOTED_INCLUDE_IN_FRAMEWORK_HEADER", "YES"),
    ("CLANG_WARN_UNGUARDED_AVAILABILITY", "YES_AGGRESSIVE"),
    ("COPY_PHASE_STRIP", "NO"),
    ("DEBUG_INFORMATION_FORMAT", '"dwarf-with-dsym"'),
    ("ENABLE_NS_ASSERTIONS", "NO"),
    ("ENABLE_STRICT_OBJC_MSGSEND", "YES"),
    ("GCC_C_LANGUAGE_STANDARD", "gnu17"),
    ("GCC_NO_COMMON_BLOCKS", "YES"),
    ("GCC_WARN_64_TO_32_BIT_CONVERSION", "YES"),
    ("GCC_WARN_ABOUT_RETURN_TYPE", "YES_ERROR"),
    ("GCC_WARN_UNDECLARED_SELECTOR", "YES"),
    ("GCC_WARN_UNINITIALIZED_AUTOS", "YES_AGGRESSIVE"),
    ("GCC_WARN_UNUSED_FUNCTION", "YES"),
    ("GCC_WARN_UNUSED_VARIABLE", "YES"),
    ("IPHONEOS_DEPLOYMENT_TARGET", "17.0"),
    ("MTL_ENABLE_DEBUG_INFO", "NO"),
    ("MTL_FAST_MATH", "YES"),
    ("SDKROOT", "iphoneos"),
    ("SWIFT_COMPILATION_MODE", "wholemodule"),
    ("SWIFT_OPTIMIZATION_LEVEL", '"-O"'),
    ("VALIDATE_PRODUCT", "YES"),
])
common_target = [
    ("ASSETCATALOG_COMPILER_APPICON_NAME", "AppIcon"),
    ("ASSETCATALOG_COMPILER_GENERATE_SWIFT_ASSET_SYMBOL_EXTENSIONS", "YES"),
    ("CODE_SIGN_STYLE", "Automatic"),
    ("CURRENT_PROJECT_VERSION", "1"),
    ("DEVELOPMENT_TEAM", "LW35FCB574"),
    ("ENABLE_PREVIEWS", "YES"),
    ("GENERATE_INFOPLIST_FILE", "YES"),
    ("INFOPLIST_KEY_NSCameraUsageDescription", '"扫描需要使用相机和激光雷达"'),
    # H3：iPhone/iPad 都只竖屏（TARGETED_DEVICE_FAMILY 保持 1,2 不动）。
    # 键名是 Xcode 生成 Info.plist 时的正式构建设置（Build settings reference：
    # INFOPLIST_KEY_UISupportedInterfaceOrientations_iPhone / _iPad，分别写
    # UISupportedInterfaceOrientations 与 UISupportedInterfaceOrientations~ipad）。
    # UIRequiresFullScreen=YES：部署目标 17.0，iPadOS 26 之前 iPad 多任务
    # （分屏/侧拉）要求声明全部四个方向，不要求全屏就不能只竖屏，构建会警告、
    # 上传会被拒；按 Apple TN3192，该键在 iPadOS 26 起已弃用，iOS/iPadOS 27
    # 用 27 SDK 构建时不再退出缩放（改离散缩放），但系统仍按声明的方向取交集，
    # 竖屏声明本身仍生效。相机类 App 本就是 Apple 列的适合退出多任务的类别。
    ("INFOPLIST_KEY_UIRequiresFullScreen", "YES"),
    ("INFOPLIST_KEY_UISupportedInterfaceOrientations_iPad", "UIInterfaceOrientationPortrait"),
    ("INFOPLIST_KEY_UISupportedInterfaceOrientations_iPhone", "UIInterfaceOrientationPortrait"),
    ("IPHONEOS_DEPLOYMENT_TARGET", "17.0"),
    ("LD_RUNPATH_SEARCH_PATHS", '(\n\t\t\t\t\t"$(inherited)",\n\t\t\t\t\t"@executable_path/Frameworks",\n\t\t\t\t)'),
    ("MARKETING_VERSION", "1.0"),
    ("PRODUCT_BUNDLE_IDENTIFIER", "com.libo.lidarscan"),
    ("PRODUCT_NAME", '"$(TARGET_NAME)"'),
    ("SUPPORTED_PLATFORMS", '"iphoneos iphonesimulator"'),
    ("SWIFT_EMBED_LIBRARIES_WITH_INSTALL", "YES"),
    ("SWIFT_VERSION", "5.0"),
    ("TARGETED_DEVICE_FAMILY", '"1,2"'),
]
config_block(target_debug, "Debug", common_target + [
    ("CODE_SIGN_IDENTITY", '"Apple Development"'),
    ("DEBUG_INFORMATION_FORMAT", "dwarf"),
    ("ENABLE_TESTABILITY", "YES"),
    ("GCC_PREPROCESSOR_DEFINITIONS", '(\n\t\t\t\t\t"DEBUG=1",\n\t\t\t\t\t"$(inherited)",\n\t\t\t\t)'),
    ("SWIFT_ACTIVE_COMPILATION_CONDITIONS", "DEBUG"),
    ("SWIFT_OPTIMIZATION_LEVEL", '"-Onone"'),
])
config_block(target_release, "Release", common_target + [
    ("CODE_SIGN_IDENTITY", '"Apple Development"'),
    ("DEBUG_INFORMATION_FORMAT", '"dwarf-with-dsym"'),
    ("SWIFT_COMPILATION_MODE", "wholemodule"),
    ("SWIFT_OPTIMIZATION_LEVEL", '"-O"'),
])
w("/* End XCBuildConfiguration section */")
w("")

# XCConfigurationList
w("/* Begin XCConfigurationList section */")
w(f"\t\t{project_config_list} /* Build configuration list for PBXProject \"LiDARScan\" */ = {{")
w("\t\t\tisa = XCConfigurationList;")
w("\t\t\tbuildConfigurations = (")
w(f"\t\t\t\t{project_debug} /* Debug */,")
w(f"\t\t\t\t{project_release} /* Release */,")
w("\t\t\t);")
w("\t\t\tdefaultConfigurationIsVisible = 0;")
w("\t\t\tdefaultConfigurationName = Release;")
w("\t\t};")
w(f"\t\t{target_config_list} /* Build configuration list for PBXNativeTarget \"LiDARScan\" */ = {{")
w("\t\t\tisa = XCConfigurationList;")
w("\t\t\tbuildConfigurations = (")
w(f"\t\t\t\t{target_debug} /* Debug */,")
w(f"\t\t\t\t{target_release} /* Release */,")
w("\t\t\t);")
w("\t\t\tdefaultConfigurationIsVisible = 0;")
w("\t\t\tdefaultConfigurationName = Release;")
w("\t\t};")
w("/* End XCConfigurationList section */")
w("")

w("\t};")
w("")
w("\trootObject = " + proj + " /* Project object */;")
w("}")

out_path = os.path.join(OUT_DIR, "project.pbxproj")
with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("wrote", out_path, os.path.getsize(out_path), "bytes")

# ---- validation: balanced braces/parens, all referenced ids defined ----
text = open(out_path, encoding="utf-8").read()
print("braces balanced:", text.count("{") == text.count("}"), text.count("{"), text.count("}"))
print("parens balanced:", text.count("(") == text.count(")"), text.count("("), text.count(")"))
import re
defined = set(re.findall(r"^\t\t([0-9A-F]{24}) /\*", text, re.M))
refs = set(re.findall(r"\b([0-9A-F]{24})\b", text))
missing = refs - defined
print("defined ids:", len(defined), "referenced ids:", len(refs), "missing:", missing if missing else "none")
print("has NSCameraUsageDescription:", "NSCameraUsageDescription" in text)
print("swift+model build files:", text.count("in Sources */ = {isa = PBXBuildFile") == len(SOURCES) + 1)
print("model once per section:", text.count("folder.mlpackage") == 1 and text.count(f"{MODEL} in Sources */,") == 1)
