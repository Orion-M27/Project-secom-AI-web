@echo off
echo ======================================================
echo  SECOM Monitor - Test Suite
echo ======================================================
echo.
echo [1] Health check
curl -s http://127.0.0.1:8000/health
echo.
echo.
echo [2] Model info
curl -s http://127.0.0.1:8000/info
echo.
echo.
echo [3] Single predict (zeros - baseline)
curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary @test_zeros.json
echo.
echo.
echo [4] Single predict (sample PASS)
curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary @test_pass.json
echo.
echo.
echo [5] Single predict (sample FAIL)
curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary @test_fail.json
echo.
echo.
echo [6] Batch CSV predict
curl -s -X POST http://127.0.0.1:8000/predict/upload -F "file=@test_batch.csv"
echo.
echo.
echo [7] Stats
curl -s http://127.0.0.1:8000/stats
echo.
echo.
echo [8] Logs (last 5)
curl -s "http://127.0.0.1:8000/logs?limit=5"
echo.
echo.
echo ======================================================
echo  Done! Check results above.
echo ======================================================
pause
