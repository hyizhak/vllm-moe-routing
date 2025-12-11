import pandas as pd
import matplotlib.pyplot as plt
import io

# 1. Prepare Data (Using the raw data)
# ---------------------------------------------------------
laser_data_str = """input_len,output_len,concurrency,num_prompts,arrival_rate,dataset,e2el,ttft,tpot,prefill,decode,infer,queue,request_throughput
_dataset_defined,dataset_defined,0,128,20,sharegpt,10914.113916107453,81.57740360911703,45.11876172083518,46.54252636100864,10832.93105194025,10879.473578301258,0.004428453394211829,3.0734353018660494
_dataset_defined,dataset_defined,0,128,4,sharegpt,10140.625718719093,74.41432599443942,40.754878299545496,44.171386885864194,10065.72832249367,10109.899709379533,0.003264714905526489,2.195406715842509
_dataset_defined,dataset_defined,0,128,2,sharegpt,9876.672110862273,68.05962292128243,39.75509300309001,41.39598611800466,9808.325560785306,9849.72154690331,0.0032857496989890933,1.5305234175207498
_dataset_defined,dataset_defined,0,128,8,sharegpt,10693.872943651513,78.57084231363842,43.085292532922054,44.74051934812451,10615.509143695817,10660.249663043942,0.003450077201705426,2.69857748457696
_dataset_defined,dataset_defined,0,128,12,sharegpt,10768.38827139727,77.17237195902271,43.65957761200913,45.33102436835179,10691.122074094892,10736.453098463244,0.0038751386455260217,2.916091130966115
_dataset_defined,dataset_defined,0,128,1,sharegpt,9172.124705663009,113.62324374931632,36.829129504206264,86.13527509442065,9058.28980406659,9144.42507916101,0.003247267159167677,0.9110787084672275
_dataset_defined,dataset_defined,0,128,16,sharegpt,10909.277521721378,80.509776751569,44.7635578975029,46.04205132636707,10828.9610806969,10875.003132023267,0.004010667908005416,3.0100261350559974"""

baseline_data_str = """input_len,output_len,concurrency,num_prompts,arrival_rate,dataset,e2el,ttft,tpot,prefill,decode,infer,queue,request_throughput
_dataset_defined,dataset_defined,0,128,20,sharegpt,10215.750519731955,75.7749451440759,42.12689327307014,43.497945567651186,10140.254071062373,10183.752016630024,0.004579800588544458,3.2924885027072994
_dataset_defined,dataset_defined,0,128,4,sharegpt,9411.305854009697,69.80784847110044,37.82158174978602,41.17375228815945,9341.183087337413,9382.356839625572,0.004194625944364816,2.3022054179388305
_dataset_defined,dataset_defined,0,128,2,sharegpt,9266.985034220852,68.61849020060617,37.317899561317454,39.37443529139273,9197.7775411724,9237.151976463792,0.003900451702065766,1.573312097553386
_dataset_defined,dataset_defined,0,128,8,sharegpt,10065.915858016524,74.4832945856615,40.55876217136428,42.04721696441993,9990.97032478312,10033.01754174754,0.0038758371374569833,2.8490851786271745
_dataset_defined,dataset_defined,0,128,12,sharegpt,10118.264411335986,75.48306561511708,41.008186656000696,42.7038359848666,10042.727747706522,10085.431583691388,0.004332236130721867,3.0947755868763758
_dataset_defined,dataset_defined,0,128,1,sharegpt,8391.476241296914,113.04936889064265,33.738267230981776,85.39620896044653,8278.255397170142,8363.651606130588,0.004483110387809575,0.9274691908378492
_dataset_defined,dataset_defined,0,128,16,sharegpt,10278.649350249907,76.9741403782973,42.1963893835659,43.287600063194986,10201.29275515501,10244.580355218204,0.004155459464527667,3.20760918990872"""

# 2. Read and Process Data
# ---------------------------------------------------------
df_laser = pd.read_csv(io.StringIO(laser_data_str))
df_baseline = pd.read_csv(io.StringIO(baseline_data_str))

# Sort by arrival_rate to ensure the lines are plotted correctly (not tangled)
df_laser = df_laser.sort_values(by='arrival_rate')
df_baseline = df_baseline.sort_values(by='arrival_rate')

# 3. Start Plotting
# ---------------------------------------------------------
# Create a canvas with 2 subplots (1 row, 2 columns)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# --- Plot 1: End-to-End Latency (Total Duration) ---
ax1.plot(df_baseline['arrival_rate'], df_baseline['e2el'], marker='o', linestyle='-', color='#1f77b4', label='Baseline (Mixtral FP8)', linewidth=2)
ax1.plot(df_laser['arrival_rate'], df_laser['e2el'], marker='s', linestyle='--', color='#d62728', label='LASER (Ours)', linewidth=2)

ax1.set_title('End-to-End Latency (E2EL)', fontsize=14, fontweight='bold')
ax1.set_xlabel('Request Rate (req/s)', fontsize=12)
ax1.set_ylabel('Latency (ms)', fontsize=12)
ax1.grid(True, linestyle='--', alpha=0.7)
ax1.legend(fontsize=11)
ax1.set_xticks(sorted(df_laser['arrival_rate'].unique())) # Force display of all rate ticks

# --- Plot 2: Time Per Output Token (TPOT - Decoding Speed) ---
# This plot demonstrates that LASER's overhead is primarily in the Decode phase
ax2.plot(df_baseline['arrival_rate'], df_baseline['tpot'], marker='o', linestyle='-', color='#1f77b4', label='Baseline')
ax2.plot(df_laser['arrival_rate'], df_laser['tpot'], marker='s', linestyle='--', color='#d62728', label='LASER (Ours)')

ax2.set_title('Time Per Output Token (TPOT)', fontsize=14, fontweight='bold')
ax2.set_xlabel('Request Rate (req/s)', fontsize=12)
ax2.set_ylabel('ms / token', fontsize=12)
ax2.grid(True, linestyle='--', alpha=0.7)
ax2.legend(fontsize=11)
ax2.set_xticks(sorted(df_laser['arrival_rate'].unique()))

# Automatically adjust layout to prevent overlap
plt.tight_layout()
# save the figure
plt.savefig("mixtral_laser_vs_baseline_comparison.png", dpi=300)