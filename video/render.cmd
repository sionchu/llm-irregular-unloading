@echo off
cd /d %~dp0
set FF=ffmpeg
echo START > render.log
call npx tsc -p . >> render.log 2>&1
echo TSC_RC=%ERRORLEVEL% >> render.log
call npx remotion still en-grid out\x_grid_res.png --frame=1160 >> render.log 2>&1
call npx remotion render Main-en out\llm_unload_white_EN.mp4 --crf 18 --concurrency 4 > render_en.log 2>&1
echo EN_RC=%ERRORLEVEL% >> render.log
call npx remotion render Main-ko out\llm_unload_white_KO.mp4 --crf 18 --concurrency 4 > render_ko.log 2>&1
echo KO_RC=%ERRORLEVEL% >> render.log
"%FF%" -y -loglevel error -i out\llm_unload_white_EN.mp4 -vf "fps=1/8,scale=640:-1,tile=4x4" -frames:v 1 -q:v 4 out\contact_white_EN.jpg
echo RENDER_DONE >> render.log
