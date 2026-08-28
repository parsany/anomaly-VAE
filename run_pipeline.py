import time, os, subprocess

# --- Python Scripts ---
scripts = [
    "./models/simple_ae_geo.py",
    "./models/cae_geo.py",
    "./models/vae_geo.py",
    "./models/beta_vae_geo.py",
    "./models/resnet_cae_geo.py",
    "./models/masked_ae_geo.py",
    "./models/contractive_ae_geo.py",
    "./models/sparse_ae_geo.py",
    "./models/denoising_ae_geo.py",
    "./models/ssim_ae_geo.py",
]

def create_dir_if_not_exists():
    if not os.path.exists("./output"):
        os.makedirs("./output")

def check_models_existing():
    for script in scripts:
        if os.path.exists(script):
            print(f"Model {script} exists.")
        else:
            print(f"Model {script} does not exist.")

def run_script(script_name):
    print(f"==========================================")
    print(f"STARTING: {script_name}")
    print(f"==========================================")
    start_time = time.time()

    try:
        subprocess.run(["python", script_name], check=True)
        elapsed = time.time() - start_time
        print(f"FINISHED: {script_name} in {elapsed:.2f} seconds")
    except subprocess.CalledProcessError as e:
        print(f"ERROR in {script_name}: {e}")


if __name__ == "__main__":
    create_dir_if_not_exists()
    check_models_existing()
    total_start = time.time()

    for script in scripts:
        run_script(script)

    print("\n==========================================")
    print(f"🎉 ALL MODELS COMPLETED in {(time.time() - total_start)/60:.2f} minutes")
    print("==========================================")
    print("Next Step: Run 'evaluate_results.py' to compare them.")
