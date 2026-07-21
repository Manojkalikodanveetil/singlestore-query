# singlestore-query
Install with pip install singlestoredb, then run e.g.:

bash
python singlestore_bulk_update.py \
  --host mydb-host.svc.singlestore.com \
  --user admin --password '***' \
  --database mydb --table orders \
  --filter "status='pending',region='EU'" \
  --set "status='cancelled',updated_by='batch_job'" \
  --dry-run
