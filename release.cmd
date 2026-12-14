@echo off
setlocal EnableExtensions
chcp 65001 >nul

cd /d "%~dp0"
set "REPO_ROOT=%CD%"
set "BUILD_DIR=%REPO_ROOT%\build\release"
set "RELEASE_DIR=%REPO_ROOT%\release"

cargo build --release
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo cargo build --release 失败，退出码：%EXIT_CODE%
    goto :done
)

if not exist "%RELEASE_DIR%" mkdir "%RELEASE_DIR%" || (
    echo 创建发布目录失败：%RELEASE_DIR%
    set "EXIT_CODE=1"
    goto :done
)

copy /y "%BUILD_DIR%\smart-background.exe" "%RELEASE_DIR%\smart-background.exe" >nul
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo 拷贝 smart-background.exe 失败，退出码：%EXIT_CODE%
    goto :done
)

for %%F in ("%BUILD_DIR%\*.dll") do (
    copy /y "%%~fF" "%RELEASE_DIR%\%%~nxF" >nul || (
        echo 拷贝 %%~nxF 失败。
        set "EXIT_CODE=1"
        goto :done
    )
)

echo.
echo 已输出绿色发布目录：%RELEASE_DIR%
for %%F in ("%RELEASE_DIR%\*") do echo   %%~nxF  ^(%%~zF bytes^)

:done
echo.
if "%EXIT_CODE%"=="0" (
    echo Release 构建完成。
) else (
    echo Release 构建失败，退出码：%EXIT_CODE%
    if /i not "%~1"=="--no-pause" pause
)

exit /b %EXIT_CODE%
