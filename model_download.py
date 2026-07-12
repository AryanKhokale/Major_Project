from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="ibm-nasa-geospatial/Prithvi-EO-1.0-100M",
    local_dir="./Prithvi"
)