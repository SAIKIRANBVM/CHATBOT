@echo off
echo Starting Milvus Docker containers...

echo.
echo 1. Starting Milvus Standalone...
docker run -d --name milvus-standalone ^
  --security-opt seccomp:unconfined ^
  -e ETCD_USE_EMBED=true ^
  -e ETCD_DATA_DIR=/var/lib/milvus/etcd ^
  -e ETCD_CONFIG_PATH=/milvus/configs/embedEtcd.yaml ^
  -e COMMON_STORAGETYPE=local ^
  -p 19530:19530 ^
  -p 9091:9091 ^
  -v %cd%/volumes/milvus:/var/lib/milvus ^
  milvusdb/milvus:latest ^
  milvus run standalone

echo.
echo 2. Starting Attu (Milvus Web UI)...
docker run -d --name attu ^
  -p 3000:3000 ^
  -e MILVUS_URL=host.docker.internal:19530 ^
  zilliz/attu:latest

echo.
echo 3. Checking container status...
docker ps | findstr milvus
docker ps | findstr attu

echo.
echo ✅ Milvus setup complete!
echo 📊 Milvus API: http://localhost:19530
echo 🖥️  Attu Web UI: http://localhost:3000
echo.
echo Wait 30 seconds for Milvus to fully start, then restart your backend.
