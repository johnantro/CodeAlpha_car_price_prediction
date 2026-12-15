
import io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# PAGE CONFIG & MODERN LAYERED UI STYLING
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Vehicle Price Prediction Studio | CodeAlpha Task 3",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .hero-box {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0ea5e9 100%);
            padding: 1.5rem 2rem;
            border-radius: 14px;
            color: #ffffff;
            margin-bottom: 1.2rem;
            border: 1px solid #334155;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
        }
        .hero-box h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: #ffffff !important;
        }
        .hero-box p {
            margin: 0.35rem 0 0 0;
            color: #e0f2fe !important;
            font-size: 0.98rem;
        }
        .layer-strip {
            background: linear-gradient(145deg, #111827 0%, #0f172a 100%);
            border-left: 5px solid #38bdf8;
            padding: 0.85rem 1.2rem;
            border-radius: 10px;
            margin-bottom: 1rem;
            color: #e2e8f0 !important;
            border-top: 1px solid #1e293b;
            border-right: 1px solid #1e293b;
            border-bottom: 1px solid #1e293b;
        }
        .layer-strip strong {
            color: #7dd3fc !important;
        }
        .prediction-card {
            background: linear-gradient(135deg, #064e3b 0%, #047857 100%);
            border: 1px solid #10b981;
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            color: #ffffff;
            box-shadow: 0 8px 22px rgba(4, 120, 87, 0.35);
            margin-top: 0.5rem;
        }
        .prediction-card h2 {
            margin: 0.25rem 0;
            font-size: 2.2rem;
            color: #ecfdf5 !important;
        }
        .info-panel {
            background: #111827;
            border: 1px solid #1e293b;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.9rem;
            color: #cbd5e1;
        }
        .info-panel h4 {
            margin: 0 0 0.4rem 0;
            color: #38bdf8 !important;
        }
        div[data-testid="stMetric"] {
            background: linear-gradient(145deg, #111827 0%, #1e293b 100%);
            border: 1px solid #334155;
            padding: 0.95rem 1.1rem;
            border-radius: 12px;
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] [data-testid="stMetricLabel"] * {
            color: #94a3b8 !important;
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
            color: #f8fafc !important;
            font-weight: 700 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

RAW_TSV_DATA = """Car_Name\tYear\tSelling_Price\tPresent_Price\tDriven_kms\tFuel_Type\tSelling_type\tTransmission\tOwner
ritz\t2014\t3.35\t5.59\t27000\tPetrol\tDealer\tManual\t0
sx4\t2013\t4.75\t9.54\t43000\tDiesel\tDealer\tManual\t0
ciaz\t2017\t7.25\t9.85\t6900\tPetrol\tDealer\tManual\t0
wagon r\t2011\t2.85\t4.15\t5200\tPetrol\tDealer\tManual\t0
swift\t2014\t4.6\t6.87\t42450\tDiesel\tDealer\tManual\t0
vitara brezza\t2018\t9.25\t9.83\t2071\tDiesel\tDealer\tManual\t0
ciaz\t2015\t6.75\t8.12\t18796\tPetrol\tDealer\tManual\t0
s cross\t2015\t6.5\t8.61\t33429\tDiesel\tDealer\tManual\t0
ciaz\t2016\t8.75\t8.89\t20273\tDiesel\tDealer\tManual\t0
ciaz\t2015\t7.45\t8.92\t42367\tDiesel\tDealer\tManual\t0
alto 800\t2017\t2.85\t3.6\t2135\tPetrol\tDealer\tManual\t0
ciaz\t2015\t6.85\t10.38\t51000\tDiesel\tDealer\tManual\t0
ciaz\t2015\t7.5\t9.94\t15000\tPetrol\tDealer\tAutomatic\t0
ertiga\t2015\t6.1\t7.71\t26000\tPetrol\tDealer\tManual\t0
dzire\t2009\t2.25\t7.21\t77427\tPetrol\tDealer\tManual\t0
ertiga\t2016\t7.75\t10.79\t43000\tDiesel\tDealer\tManual\t0
ertiga\t2015\t7.25\t10.79\t41678\tDiesel\tDealer\tManual\t0
ertiga\t2016\t7.75\t10.79\t43000\tDiesel\tDealer\tManual\t0
wagon r\t2015\t3.25\t5.09\t35500\tCNG\tDealer\tManual\t0
sx4\t2010\t2.65\t7.98\t41442\tPetrol\tDealer\tManual\t0
alto k10\t2016\t2.85\t3.95\t25000\tPetrol\tDealer\tManual\t0
ignis\t2017\t4.9\t5.71\t2400\tPetrol\tDealer\tManual\t0
sx4\t2011\t4.4\t8.01\t50000\tPetrol\tDealer\tAutomatic\t0
alto k10\t2014\t2.5\t3.46\t45280\tPetrol\tDealer\tManual\t0
wagon r\t2013\t2.9\t4.41\t56879\tPetrol\tDealer\tManual\t0
swift\t2011\t3\t4.99\t20000\tPetrol\tDealer\tManual\t0
swift\t2013\t4.15\t5.87\t55138\tPetrol\tDealer\tManual\t0
swift\t2017\t6\t6.49\t16200\tPetrol\tIndividual\tManual\t0
alto k10\t2010\t1.95\t3.95\t44542\tPetrol\tDealer\tManual\t0
ciaz\t2015\t7.45\t10.38\t45000\tDiesel\tDealer\tManual\t0
ritz\t2012\t3.1\t5.98\t51439\tDiesel\tDealer\tManual\t0
ritz\t2011\t2.35\t4.89\t54200\tPetrol\tDealer\tManual\t0
swift\t2014\t4.95\t7.49\t39000\tDiesel\tDealer\tManual\t0
ertiga\t2014\t6\t9.95\t45000\tDiesel\tDealer\tManual\t0
dzire\t2014\t5.5\t8.06\t45000\tDiesel\tDealer\tManual\t0
sx4\t2011\t2.95\t7.74\t49998\tCNG\tDealer\tManual\t0
dzire\t2015\t4.65\t7.2\t48767\tPetrol\tDealer\tManual\t0
800\t2003\t0.35\t2.28\t127000\tPetrol\tIndividual\tManual\t0
alto k10\t2016\t3\t3.76\t10079\tPetrol\tDealer\tManual\t0
sx4\t2003\t2.25\t7.98\t62000\tPetrol\tDealer\tManual\t0
baleno\t2016\t5.85\t7.87\t24524\tPetrol\tDealer\tAutomatic\t0
alto k10\t2014\t2.55\t3.98\t46706\tPetrol\tDealer\tManual\t0
sx4\t2008\t1.95\t7.15\t58000\tPetrol\tDealer\tManual\t0
dzire\t2014\t5.5\t8.06\t45780\tDiesel\tDealer\tManual\t0
omni\t2012\t1.25\t2.69\t50000\tPetrol\tDealer\tManual\t0
ciaz\t2014\t7.5\t12.04\t15000\tPetrol\tDealer\tAutomatic\t0
ritz\t2013\t2.65\t4.89\t64532\tPetrol\tDealer\tManual\t0
wagon r\t2006\t1.05\t4.15\t65000\tPetrol\tDealer\tManual\t0
ertiga\t2015\t5.8\t7.71\t25870\tPetrol\tDealer\tManual\t0
ciaz\t2017\t7.75\t9.29\t37000\tPetrol\tDealer\tAutomatic\t0
fortuner\t2012\t14.9\t30.61\t104707\tDiesel\tDealer\tAutomatic\t0
fortuner\t2015\t23\t30.61\t40000\tDiesel\tDealer\tAutomatic\t0
innova\t2017\t18\t19.77\t15000\tDiesel\tDealer\tAutomatic\t0
fortuner\t2013\t16\t30.61\t135000\tDiesel\tIndividual\tAutomatic\t0
innova\t2005\t2.75\t10.21\t90000\tPetrol\tIndividual\tManual\t0
corolla altis\t2009\t3.6\t15.04\t70000\tPetrol\tDealer\tAutomatic\t0
etios cross\t2015\t4.5\t7.27\t40534\tPetrol\tDealer\tManual\t0
corolla altis\t2010\t4.75\t18.54\t50000\tPetrol\tDealer\tManual\t0
etios g\t2014\t4.1\t6.8\t39485\tPetrol\tDealer\tManual\t1
fortuner\t2014\t19.99\t35.96\t41000\tDiesel\tDealer\tAutomatic\t0
corolla altis\t2013\t6.95\t18.61\t40001\tPetrol\tDealer\tManual\t0
etios cross\t2015\t4.5\t7.7\t40588\tPetrol\tDealer\tManual\t0
fortuner\t2014\t18.75\t35.96\t78000\tDiesel\tDealer\tAutomatic\t0
fortuner\t2015\t23.5\t35.96\t47000\tDiesel\tDealer\tAutomatic\t0
fortuner\t2017\t33\t36.23\t6000\tDiesel\tDealer\tAutomatic\t0
etios liva\t2014\t4.75\t6.95\t45000\tDiesel\tDealer\tManual\t0
innova\t2017\t19.75\t23.15\t11000\tPetrol\tDealer\tAutomatic\t0
fortuner\t2010\t9.25\t20.45\t59000\tDiesel\tDealer\tManual\t0
corolla altis\t2011\t4.35\t13.74\t88000\tPetrol\tDealer\tManual\t0
corolla altis\t2016\t14.25\t20.91\t12000\tPetrol\tDealer\tManual\t0
etios liva\t2014\t3.95\t6.76\t71000\tDiesel\tDealer\tManual\t0
corolla altis\t2011\t4.5\t12.48\t45000\tDiesel\tDealer\tManual\t0
corolla altis\t2013\t7.45\t18.61\t56001\tPetrol\tDealer\tManual\t0
etios liva\t2011\t2.65\t5.71\t43000\tPetrol\tDealer\tManual\t0
etios cross\t2014\t4.9\t8.93\t83000\tDiesel\tDealer\tManual\t0
etios g\t2015\t3.95\t6.8\t36000\tPetrol\tDealer\tManual\t0
corolla altis\t2013\t5.5\t14.68\t72000\tPetrol\tDealer\tManual\t0
corolla\t2004\t1.5\t12.35\t135154\tPetrol\tDealer\tAutomatic\t0
corolla altis\t2010\t5.25\t22.83\t80000\tPetrol\tDealer\tAutomatic\t0
fortuner\t2012\t14.5\t30.61\t89000\tDiesel\tDealer\tAutomatic\t0
corolla altis\t2016\t14.73\t14.89\t23000\tDiesel\tDealer\tManual\t0
etios gd\t2015\t4.75\t7.85\t40000\tDiesel\tDealer\tManual\t0
innova\t2017\t23\t25.39\t15000\tDiesel\tDealer\tAutomatic\t0
innova\t2015\t12.5\t13.46\t38000\tDiesel\tDealer\tManual\t0
innova\t2005\t3.49\t13.46\t197176\tDiesel\tDealer\tManual\t0
camry\t2006\t2.5\t23.73\t142000\tPetrol\tIndividual\tAutomatic\t3
land cruiser\t2010\t35\t92.6\t78000\tDiesel\tDealer\tManual\t0
corolla altis\t2012\t5.9\t13.74\t56000\tPetrol\tDealer\tManual\t0
etios liva\t2013\t3.45\t6.05\t47000\tPetrol\tDealer\tManual\t0
etios g\t2014\t4.75\t6.76\t40000\tPetrol\tDealer\tManual\t0
corolla altis\t2009\t3.8\t18.61\t62000\tPetrol\tDealer\tManual\t0
innova\t2014\t11.25\t16.09\t58242\tDiesel\tDealer\tManual\t0
innova\t2005\t3.51\t13.7\t75000\tPetrol\tDealer\tManual\t0
fortuner\t2015\t23\t30.61\t40000\tDiesel\tDealer\tAutomatic\t0
corolla altis\t2008\t4\t22.78\t89000\tPetrol\tDealer\tAutomatic\t0
corolla altis\t2012\t5.85\t18.61\t72000\tPetrol\tDealer\tManual\t0
innova\t2016\t20.75\t25.39\t29000\tDiesel\tDealer\tAutomatic\t0
corolla altis\t2017\t17\t18.64\t8700\tPetrol\tDealer\tManual\t0
corolla altis\t2013\t7.05\t18.61\t45000\tPetrol\tDealer\tManual\t0
fortuner\t2010\t9.65\t20.45\t50024\tDiesel\tDealer\tManual\t0
Royal Enfield Thunder 500\t2016\t1.75\t1.9\t3000\tPetrol\tIndividual\tManual\t0
UM Renegade Mojave\t2017\t1.7\t1.82\t1400\tPetrol\tIndividual\tManual\t0
KTM RC200\t2017\t1.65\t1.78\t4000\tPetrol\tIndividual\tManual\t0
Bajaj Dominar 400\t2017\t1.45\t1.6\t1200\tPetrol\tIndividual\tManual\t0
Royal Enfield Classic 350\t2017\t1.35\t1.47\t4100\tPetrol\tIndividual\tManual\t0
KTM RC390\t2015\t1.35\t2.37\t21700\tPetrol\tIndividual\tManual\t0
Hyosung GT250R\t2014\t1.35\t3.45\t16500\tPetrol\tIndividual\tManual\t1
Royal Enfield Thunder 350\t2013\t1.25\t1.5\t15000\tPetrol\tIndividual\tManual\t0
Royal Enfield Thunder 350\t2016\t1.2\t1.5\t18000\tPetrol\tIndividual\tManual\t0
Royal Enfield Classic 350\t2017\t1.2\t1.47\t11000\tPetrol\tIndividual\tManual\t0
KTM RC200\t2016\t1.2\t1.78\t6000\tPetrol\tIndividual\tManual\t0
Royal Enfield Thunder 350\t2016\t1.15\t1.5\t8700\tPetrol\tIndividual\tManual\t0
KTM 390 Duke\t2014\t1.15\t2.4\t7000\tPetrol\tIndividual\tManual\t0
Mahindra Mojo XT300\t2016\t1.15\t1.4\t35000\tPetrol\tIndividual\tManual\t0
Royal Enfield Classic 350\t2015\t1.15\t1.47\t17000\tPetrol\tIndividual\tManual\t0
Royal Enfield Classic 350\t2015\t1.11\t1.47\t17500\tPetrol\tIndividual\tManual\t0
Royal Enfield Classic 350\t2013\t1.1\t1.47\t33000\tPetrol\tIndividual\tManual\t0
Royal Enfield Thunder 500\t2015\t1.1\t1.9\t14000\tPetrol\tIndividual\tManual\t0
Royal Enfield Classic 350\t2015\t1.1\t1.47\t26000\tPetrol\tIndividual\tManual\t0
Royal Enfield Thunder 500\t2013\t1.05\t1.9\t5400\tPetrol\tIndividual\tManual\t0
Bajaj Pulsar RS200\t2016\t1.05\t1.26\t5700\tPetrol\tIndividual\tManual\t0
Royal Enfield Thunder 350\t2011\t1.05\t1.5\t6900\tPetrol\tIndividual\tManual\t0
Royal Enfield Bullet 350\t2016\t1.05\t1.17\t6000\tPetrol\tIndividual\tManual\t0
Royal Enfield Classic 350\t2013\t1\t1.47\t46500\tPetrol\tIndividual\tManual\t0
Royal Enfield Classic 500\t2012\t0.95\t1.75\t11500\tPetrol\tIndividual\tManual\t0
Royal Enfield Classic 500\t2009\t0.9\t1.75\t40000\tPetrol\tIndividual\tManual\t0
Bajaj Avenger 220\t2017\t0.9\t0.95\t1300\tPetrol\tIndividual\tManual\t0
Bajaj Avenger 150\t2016\t0.75\t0.8\t7000\tPetrol\tIndividual\tManual\t0
Honda CB Hornet 160R\t2017\t0.8\t0.87\t3000\tPetrol\tIndividual\tManual\t0
Yamaha FZ S V 2.0\t2017\t0.78\t0.84\t5000\tPetrol\tIndividual\tManual\t0
Honda CB Hornet 160R\t2017\t0.75\t0.87\t11000\tPetrol\tIndividual\tManual\t0
Yamaha FZ 16\t2015\t0.75\t0.82\t18000\tPetrol\tIndividual\tManual\t0
Bajaj Avenger 220\t2017\t0.75\t0.95\t3500\tPetrol\tIndividual\tManual\t0
Bajaj Avenger 220\t2016\t0.72\t0.95\t500\tPetrol\tIndividual\tManual\t0
TVS Apache RTR 160\t2017\t0.65\t0.81\t11800\tPetrol\tIndividual\tManual\t0
Bajaj Pulsar 150\t2015\t0.65\t0.74\t5000\tPetrol\tIndividual\tManual\t0
Honda CBR 150\t2014\t0.65\t1.2\t23500\tPetrol\tIndividual\tManual\t0
Hero Extreme\t2013\t0.65\t0.787\t16000\tPetrol\tIndividual\tManual\t0
Honda CB Hornet 160R\t2016\t0.6\t0.87\t15000\tPetrol\tIndividual\tManual\t0
Bajaj Avenger 220 dtsi\t2015\t0.6\t0.95\t16600\tPetrol\tIndividual\tManual\t0
Honda CBR 150\t2013\t0.6\t1.2\t32000\tPetrol\tIndividual\tManual\t0
Bajaj Avenger 150 street\t2016\t0.6\t0.8\t20000\tPetrol\tIndividual\tManual\t0
Yamaha FZ  v 2.0\t2015\t0.6\t0.84\t29000\tPetrol\tIndividual\tManual\t0
Yamaha FZ  v 2.0\t2016\t0.6\t0.84\t25000\tPetrol\tIndividual\tManual\t0
Bajaj Pulsar  NS 200\t2014\t0.6\t0.99\t25000\tPetrol\tIndividual\tManual\t0
TVS Apache RTR 160\t2012\t0.6\t0.81\t19000\tPetrol\tIndividual\tManual\t0
Hero Extreme\t2014\t0.55\t0.787\t15000\tPetrol\tIndividual\tManual\t0
Yamaha FZ S V 2.0\t2015\t0.55\t0.84\t58000\tPetrol\tIndividual\tManual\t0
Bajaj Pulsar 220 F\t2010\t0.52\t0.94\t45000\tPetrol\tIndividual\tManual\t0
Bajaj Pulsar 220 F\t2016\t0.51\t0.94\t24000\tPetrol\tIndividual\tManual\t0
TVS Apache RTR 180\t2011\t0.5\t0.826\t6000\tPetrol\tIndividual\tManual\t0
Hero Passion X pro\t2016\t0.5\t0.55\t31000\tPetrol\tIndividual\tManual\t0
Bajaj Pulsar NS 200\t2012\t0.5\t0.99\t13000\tPetrol\tIndividual\tManual\t0
Bajaj Pulsar NS 200\t2013\t0.5\t0.99\t45000\tPetrol\tIndividual\tManual\t0
Yamaha Fazer\t2014\t0.5\t0.88\t8000\tPetrol\tIndividual\tManual\t0
Honda Activa 4G\t2017\t0.48\t0.51\t4300\tPetrol\tIndividual\tAutomatic\t0
TVS Sport\t2017\t0.48\t0.52\t15000\tPetrol\tIndividual\tManual\t0
Yamaha FZ S V 2.0\t2015\t0.48\t0.84\t23000\tPetrol\tIndividual\tManual\t0
Honda Dream Yuga\t2017\t0.48\t0.54\t8600\tPetrol\tIndividual\tManual\t0
Honda Activa 4G\t2017\t0.45\t0.51\t4000\tPetrol\tIndividual\tAutomatic\t0
Bajaj Avenger Street 220\t2011\t0.45\t0.95\t24000\tPetrol\tIndividual\tManual\t0
TVS Apache RTR 180\t2014\t0.45\t0.826\t23000\tPetrol\tIndividual\tManual\t0
Bajaj Pulsar NS 200\t2012\t0.45\t0.99\t14500\tPetrol\tIndividual\tManual\t0
Bajaj Avenger 220 dtsi\t2010\t0.45\t0.95\t27000\tPetrol\tIndividual\tManual\t0
Hero Splender iSmart\t2016\t0.45\t0.54\t14000\tPetrol\tIndividual\tManual\t0
Activa 3g\t2016\t0.45\t0.54\t500\tPetrol\tIndividual\tAutomatic\t0
Hero Passion Pro\t2016\t0.45\t0.55\t1000\tPetrol\tIndividual\tManual\t0
TVS Apache RTR 160\t2014\t0.42\t0.81\t42000\tPetrol\tIndividual\tManual\t0
Honda CB Trigger\t2013\t0.42\t0.73\t12000\tPetrol\tIndividual\tManual\t0
Hero Splender iSmart\t2015\t0.4\t0.54\t14000\tPetrol\tIndividual\tManual\t0
Yamaha FZ S\t2012\t0.4\t0.83\t5500\tPetrol\tIndividual\tManual\t0
Hero Passion Pro\t2015\t0.4\t0.55\t6700\tPetrol\tIndividual\tManual\t0
Bajaj Pulsar 135 LS\t2014\t0.4\t0.64\t13700\tPetrol\tIndividual\tManual\t0
Activa 4g\t2017\t0.4\t0.51\t1300\tPetrol\tIndividual\tAutomatic\t0
Honda CB Unicorn\t2015\t0.38\t0.72\t38600\tPetrol\tIndividual\tManual\t0
Hero Honda CBZ extreme\t2011\t0.38\t0.787\t75000\tPetrol\tIndividual\tManual\t0
Honda Karizma\t2011\t0.35\t1.05\t30000\tPetrol\tIndividual\tManual\t0
Honda Activa 125\t2016\t0.35\t0.57\t24000\tPetrol\tIndividual\tAutomatic\t0
TVS Jupyter\t2014\t0.35\t0.52\t19000\tPetrol\tIndividual\tAutomatic\t0
Honda Karizma\t2010\t0.31\t1.05\t213000\tPetrol\tIndividual\tManual\t0
Hero Honda Passion Pro\t2012\t0.3\t0.51\t60000\tPetrol\tIndividual\tManual\t0
Hero Splender Plus\t2016\t0.3\t0.48\t50000\tPetrol\tIndividual\tManual\t0
Honda CB Shine\t2013\t0.3\t0.58\t30000\tPetrol\tIndividual\tManual\t0
Bajaj Discover 100\t2013\t0.27\t0.47\t21000\tPetrol\tIndividual\tManual\t0
Bajaj Pulsar 150\t2008\t0.25\t0.75\t26000\tPetrol\tIndividual\tManual\t1
Suzuki Access 125\t2008\t0.25\t0.58\t1900\tPetrol\tIndividual\tAutomatic\t0
TVS Wego\t2010\t0.25\t0.52\t22000\tPetrol\tIndividual\tAutomatic\t0
Honda CB twister\t2013\t0.25\t0.51\t32000\tPetrol\tIndividual\tManual\t0
Hero Glamour\t2013\t0.25\t0.57\t18000\tPetrol\tIndividual\tManual\t0
Hero Super Splendor\t2005\t0.2\t0.57\t55000\tPetrol\tIndividual\tManual\t0
Bajaj Pulsar 150\t2008\t0.2\t0.75\t60000\tPetrol\tIndividual\tManual\t0
Bajaj Discover 125\t2012\t0.2\t0.57\t25000\tPetrol\tIndividual\tManual\t1
Hero Hunk\t2007\t0.2\t0.75\t49000\tPetrol\tIndividual\tManual\t1
Hero  Ignitor Disc\t2013\t0.2\t0.65\t24000\tPetrol\tIndividual\tManual\t1
Hero  CBZ Xtreme\t2008\t0.2\t0.787\t50000\tPetrol\tIndividual\tManual\t0
Bajaj  ct 100\t2015\t0.18\t0.32\t35000\tPetrol\tIndividual\tManual\t0
Activa 3g\t2008\t0.17\t0.52\t500000\tPetrol\tIndividual\tAutomatic\t0
Honda CB twister\t2010\t0.16\t0.51\t33000\tPetrol\tIndividual\tManual\t0
Bajaj Discover 125\t2011\t0.15\t0.57\t35000\tPetrol\tIndividual\tManual\t1
Honda CB Shine\t2007\t0.12\t0.58\t53000\tPetrol\tIndividual\tManual\t0
Bajaj Pulsar 150\t2006\t0.1\t0.75\t92233\tPetrol\tIndividual\tManual\t0
i20\t2010\t3.25\t6.79\t58000\tDiesel\tDealer\tManual\t1
grand i10\t2015\t4.4\t5.7\t28200\tPetrol\tDealer\tManual\t0
i10\t2011\t2.95\t4.6\t53460\tPetrol\tDealer\tManual\t0
eon\t2015\t2.75\t4.43\t28282\tPetrol\tDealer\tManual\t0
grand i10\t2016\t5.25\t5.7\t3493\tPetrol\tDealer\tManual\t1
xcent\t2017\t5.75\t7.13\t12479\tPetrol\tDealer\tManual\t0
grand i10\t2015\t5.15\t5.7\t34797\tPetrol\tDealer\tAutomatic\t0
i20\t2017\t7.9\t8.1\t3435\tPetrol\tDealer\tManual\t0
grand i10\t2015\t4.85\t5.7\t21125\tDiesel\tDealer\tManual\t0
i10\t2012\t3.1\t4.6\t35775\tPetrol\tDealer\tManual\t0
elantra\t2015\t11.75\t14.79\t43535\tDiesel\tDealer\tManual\t0
creta\t2016\t11.25\t13.6\t22671\tPetrol\tDealer\tManual\t0
i20\t2011\t2.9\t6.79\t31604\tPetrol\tDealer\tManual\t0
grand i10\t2017\t5.25\t5.7\t20114\tPetrol\tDealer\tManual\t0
verna\t2012\t4.5\t9.4\t36100\tPetrol\tDealer\tManual\t0
eon\t2016\t2.9\t4.43\t12500\tPetrol\tDealer\tManual\t0
eon\t2016\t3.15\t4.43\t15000\tPetrol\tDealer\tManual\t0
verna\t2014\t6.45\t8.4\t45078\tPetrol\tDealer\tManual\t0
verna\t2012\t4.5\t9.4\t36000\tPetrol\tDealer\tManual\t0
eon\t2017\t3.5\t5.43\t38488\tPetrol\tDealer\tManual\t0
i20\t2013\t4.5\t6.79\t32000\tPetrol\tDealer\tAutomatic\t0
i20\t2014\t6\t7.6\t77632\tDiesel\tDealer\tManual\t0
verna\t2015\t8.25\t9.4\t61381\tDiesel\tDealer\tManual\t0
verna\t2013\t5.11\t9.4\t36198\tPetrol\tDealer\tAutomatic\t0
i10\t2011\t2.7\t4.6\t22517\tPetrol\tDealer\tManual\t0
grand i10\t2015\t5.25\t5.7\t24678\tPetrol\tDealer\tManual\t0
i10\t2011\t2.55\t4.43\t57000\tPetrol\tDealer\tManual\t0
verna\t2012\t4.95\t9.4\t60000\tDiesel\tDealer\tManual\t0
i20\t2012\t3.1\t6.79\t52132\tDiesel\tDealer\tManual\t0
verna\t2013\t6.15\t9.4\t45000\tDiesel\tDealer\tManual\t0
verna\t2017\t9.25\t9.4\t15001\tPetrol\tDealer\tManual\t0
elantra\t2015\t11.45\t14.79\t12900\tPetrol\tDealer\tAutomatic\t0
grand i10\t2013\t3.9\t5.7\t53000\tDiesel\tDealer\tManual\t0
grand i10\t2015\t5.5\t5.7\t4492\tPetrol\tDealer\tManual\t0
verna\t2017\t9.1\t9.4\t15141\tPetrol\tDealer\tManual\t0
eon\t2016\t3.1\t4.43\t11849\tPetrol\tDealer\tManual\t0
creta\t2015\t11.25\t13.6\t68000\tDiesel\tDealer\tManual\t0
verna\t2013\t4.8\t9.4\t60241\tPetrol\tDealer\tManual\t0
eon\t2012\t2\t4.43\t23709\tPetrol\tDealer\tManual\t0
verna\t2012\t5.35\t9.4\t32322\tDiesel\tDealer\tManual\t0
xcent\t2015\t4.75\t7.13\t35866\tPetrol\tDealer\tManual\t1
xcent\t2014\t4.4\t7.13\t34000\tPetrol\tDealer\tManual\t0
i20\t2016\t6.25\t7.6\t7000\tPetrol\tDealer\tManual\t0
verna\t2013\t5.95\t9.4\t49000\tDiesel\tDealer\tManual\t0
verna\t2012\t5.2\t9.4\t71000\tDiesel\tDealer\tManual\t0
i20\t2012\t3.75\t6.79\t35000\tPetrol\tDealer\tManual\t0
verna\t2015\t5.95\t9.4\t36000\tPetrol\tDealer\tManual\t0
i10\t2013\t4\t4.6\t30000\tPetrol\tDealer\tManual\t0
i20\t2016\t5.25\t7.6\t17000\tPetrol\tDealer\tManual\t0
creta\t2016\t12.9\t13.6\t35934\tDiesel\tDealer\tManual\t0
city\t2013\t5\t9.9\t56701\tPetrol\tDealer\tManual\t0
brio\t2015\t5.4\t6.82\t31427\tPetrol\tDealer\tAutomatic\t0
city\t2014\t7.2\t9.9\t48000\tDiesel\tDealer\tMa\t13.6\t21780\tPetrol\tDealer\tManual\t0
jazz\t2016\t6\t8.4\t4000\tPetrol\tDealer\tManual\t0"""


def load_raw_table(file_obj=None) -> pd.DataFrame:
    """Loads uploaded CSV/TSV or parses the built-in vehicle dataset cleanly."""
    if file_obj is not None:
        raw_bytes = file_obj.getvalue()
        text = raw_bytes.decode("utf-8", errors="replace")
        sep = "\t" if text.count("\t") > text.count(",") else ","
        return pd.read_csv(io.StringIO(text), sep=sep)

    expected_cols = [
        "Car_Name",
        "Year",
        "Selling_Price",
        "Present_Price",
        "Driven_kms",
        "Fuel_Type",
        "Selling_type",
        "Transmission",
        "Owner",
    ]
    cleaned_lines = []
    for idx, line in enumerate(RAW_TSV_DATA.strip().splitlines()):
        parts = [p.strip() for p in line.split("\t")]
        if idx == 0:
            cleaned_lines.append("\t".join(parts[: len(expected_cols)]))
            continue
        if len(parts) == len(expected_cols):
            cleaned_lines.append("\t".join(parts))
        elif len(parts) > len(expected_cols):
            # Handle shifted/malformed lines gracefully by parsing valid trailing 9-field record if present
            cleaned_lines.append("\t".join(parts[: len(expected_cols)]))
            if len(parts) >= len(expected_cols) + 5:
                tail = parts[-len(expected_cols) :]
                cleaned_lines.append("\t".join(tail))

    return pd.read_csv(io.StringIO("\n".join(cleaned_lines)), sep="\t")


def engineer_vehicle_features(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Cleans columns, handles types, and creates domain features for price regression."""
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    rename_map = {}
    for col in df.columns:
        low = col.lower()
        if low in {"car_name", "model", "name"}:
            rename_map[col] = "Car_Name"
        elif low == "year":
            rename_map[col] = "Year"
        elif low in {"selling_price", "price"}:
            rename_map[col] = "Selling_Price"
        elif low in {"present_price", "ex_showroom_price"}:
            rename_map[col] = "Present_Price"
        elif low in {"driven_kms", "kms_driven", "km_driven"}:
            rename_map[col] = "Driven_kms"
        elif low in {"fuel_type", "fuel"}:
            rename_map[col] = "Fuel_Type"
        elif low in {"selling_type", "seller_type"}:
            rename_map[col] = "Selling_type"
        elif low == "transmission":
            rename_map[col] = "Transmission"
        elif low == "owner":
            rename_map[col] = "Owner"

    df = df.rename(columns=rename_map)

    for c in ["Car_Name", "Fuel_Type", "Selling_type", "Transmission"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)

    for num_c in ["Year", "Selling_Price", "Present_Price", "Driven_kms", "Owner"]:
        if num_c in df.columns:
            df[num_c] = pd.to_numeric(df[num_c], errors="coerce")

    df = df.dropna(subset=["Car_Name", "Year", "Selling_Price", "Present_Price", "Driven_kms"]).copy()
    df["Year"] = df["Year"].astype(int)
    df["Owner"] = df["Owner"].fillna(0).astype(int)

    # Feature Engineering
    current_year = 2026
    df["Car_Age"] = (current_year - df["Year"]).clip(lower=1)
    df["Kms_Per_Year"] = (df["Driven_kms"] / df["Car_Age"]).round(1)
    df["Price_Gap_Lakhs"] = (df["Present_Price"] - df["Selling_Price"]).round(2)

    # Brand / Model Goodwill Proxy based on Present_Price & retention relative to segment median
    model_present_med = df.groupby("Car_Name")["Present_Price"].transform("median")
    overall_present_med = max(float(df["Present_Price"].median()), 0.1)
    df["Model_Goodwill_Index"] = (model_present_med / overall_present_med).round(2)

    keep_cols = [
        "Car_Name",
        "Year",
        "Car_Age",
        "Present_Price",
        "Driven_kms",
        "Kms_Per_Year",
        "Model_Goodwill_Index",
        "Fuel_Type",
        "Selling_type",
        "Transmission",
        "Owner",
        "Price_Gap_Lakhs",
        "Selling_Price",
    ]
    available = [c for c in keep_cols if c in df.columns]
    return df[available], "Selling_Price"


@st.cache_resource
def train_regression_models(df: pd.DataFrame, target_col: str, test_size: float):
    # Exclude target and Price_Gap_Lakhs (which directly uses Selling_Price) from input features
    feature_df = df.drop(columns=[target_col, "Price_Gap_Lakhs"], errors="ignore")
    y = df[target_col]

    cat_cols = feature_df.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    models = {
        "Random Forest Regressor": RandomForestRegressor(n_estimators=220, random_state=42),
        "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=160, random_state=42),
        "Linear Regression": LinearRegression(),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        feature_df, y, test_size=test_size, random_state=42
    )

    pipelines = {}
    metrics = {}

    for name, estimator in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

        pipelines[name] = pipe
        metrics[name] = {
            "R2 Score": round(r2, 4),
            "MAE": round(mae, 3),
            "RMSE": round(rmse, 3),
            "y_test": y_test.values,
            "y_pred": preds,
        }

    return pipelines, metrics, num_cols, cat_cols


# ---------------------------------------------------------------------------
# HERO HEADER & SIDEBAR
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1>Vehicle & Car Price Prediction Studio</h1>
        <p>CodeAlpha Data Science — Task 3 | Model-Driven Price Prediction, Feature Engineering & Evaluation</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 1. Dataset Source")
    uploaded_file = st.file_uploader("Upload Custom CSV / TSV", type=["csv", "tsv", "txt"])
    raw_df = load_raw_table(uploaded_file)

    if uploaded_file is not None:
        st.success(f"Loaded: {uploaded_file.name}")
    else:
        st.info(f"Using your provided dataset ({len(raw_df)} clean records).")

    df, target_col = engineer_vehicle_features(raw_df)

    st.divider()
    st.markdown("### 2. Regression Model")
    test_pct = st.slider("Test Split (%)", min_value=15, max_value=35, value=20, step=5)
    pipelines, metrics, num_cols, cat_cols = train_regression_models(df, target_col, test_pct / 100.0)

    selected_model = st.selectbox("Select Regression Model", options=list(pipelines.keys()), index=0)
    active_pipe = pipelines[selected_model]
    active_metrics = metrics[selected_model]


# ---------------------------------------------------------------------------
# 4-LAYER APPLICATION TABS
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Layer 1: Model Price Predictor",
        "Layer 2: Model Evaluation",
        "Layer 3: Preprocessing & Features",
        "Layer 4: EDA & Real-World Insights",
    ]
)

# --- LAYER 1: PREDICTOR WITH CAR / BIKE MODEL SELECTION ---
with tab1:
    st.markdown(
        """
        <div class="layer-strip">
            <strong>Layer 1 — Interactive Model Price Predictor:</strong> Select any vehicle model from your dataset—typical specifications auto-populate and can be adjusted before predicting resale price.
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.45, 1.0], gap="large")

    with left_col:
        model_options = sorted(df["Car_Name"].unique().tolist())
        chosen_model = st.selectbox("Select Car / Bike Model", options=model_options)

        subset = df[df["Car_Name"] == chosen_model]
        default_present = round(float(subset["Present_Price"].median()), 2)
        default_year = int(subset["Year"].median())
        default_kms = int(subset["Driven_kms"].median())
        default_gw = round(float(subset["Model_Goodwill_Index"].median()), 2)
        default_fuel = str(subset["Fuel_Type"].mode()[0])
        default_sell = str(subset["Selling_type"].mode()[0])
        default_trans = str(subset["Transmission"].mode()[0])
        default_owner = int(subset["Owner"].mode()[0])

        fuel_list = sorted(df["Fuel_Type"].unique().tolist())
        sell_list = sorted(df["Selling_type"].unique().tolist())
        trans_list = sorted(df["Transmission"].unique().tolist())
        owner_list = sorted(df["Owner"].unique().tolist())

        c1, c2 = st.columns(2)
        year_in = c1.number_input(
            "Manufacturing Year",
            min_value=1998,
            max_value=2026,
            value=default_year,
            step=1,
            key=f"yr_{chosen_model}",
        )
        present_price_in = c2.number_input(
            "Present / Ex-Showroom Price (Lakhs)",
            min_value=0.1,
            max_value=150.0,
            value=max(0.1, default_present),
            step=0.1,
            key=f"pp_{chosen_model}",
        )

        c3, c4 = st.columns(2)
        kms_in = c3.number_input(
            "Driven Kilometers",
            min_value=0,
            max_value=1000000,
            value=max(0, default_kms),
            step=1000,
            key=f"kms_{chosen_model}",
        )
        owner_in = c4.selectbox(
            "Previous Owners",
            options=owner_list,
            index=owner_list.index(default_owner) if default_owner in owner_list else 0,
            key=f"own_{chosen_model}",
        )

        c5, c6, c7 = st.columns(3)
        fuel_in = c5.selectbox(
            "Fuel Type",
            options=fuel_list,
            index=fuel_list.index(default_fuel) if default_fuel in fuel_list else 0,
            key=f"fuel_{chosen_model}",
        )
        sell_in = c6.selectbox(
            "Selling Type",
            options=sell_list,
            index=sell_list.index(default_sell) if default_sell in sell_list else 0,
            key=f"sell_{chosen_model}",
        )
        trans_in = c7.selectbox(
            "Transmission",
            options=trans_list,
            index=trans_list.index(default_trans) if default_trans in trans_list else 0,
            key=f"tr_{chosen_model}",
        )

    with right_col:
        car_age_val = max(1, 2026 - int(year_in))
        kms_per_yr_val = round(float(kms_in) / car_age_val, 1)

        sample_input = pd.DataFrame(
            [
                {
                    "Car_Name": chosen_model,
                    "Year": int(year_in),
                    "Car_Age": car_age_val,
                    "Present_Price": float(present_price_in),
                    "Driven_kms": int(kms_in),
                    "Kms_Per_Year": kms_per_yr_val,
                    "Model_Goodwill_Index": default_gw,
                    "Fuel_Type": fuel_in,
                    "Selling_type": sell_in,
                    "Transmission": trans_in,
                    "Owner": int(owner_in),
                }
            ]
        )

        pred_val = max(0.05, float(active_pipe.predict(sample_input)[0]))
        low_band = round(pred_val * 0.92, 2)
        high_band = round(pred_val * 1.08, 2)

        st.markdown(
            f"""
            <div class="prediction-card">
                <div style="font-size:0.88rem; text-transform:uppercase; letter-spacing:0.06em; color:#a7f3d0;">
                    {chosen_model.title()} ({year_in}) • Predicted Selling Price
                </div>
                <h2>₹ {pred_val:,.2f} Lakhs</h2>
                <div style="font-size:0.95rem; color:#d1fae5;">
                    Estimated Market Range: <strong>₹ {low_band:,.2f}L – ₹ {high_band:,.2f}L</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        m1.metric("Model R² Score", f"{active_metrics['R2 Score']:.3f}")
        m2.metric("Annual Usage", f"{kms_per_yr_val:,.0f} km/yr")

        st.markdown(
            f"""
            <div class="info-panel">
                <h4>Selected Configuration</h4>
                <strong>{chosen_model.title()}</strong> • Year <strong>{year_in}</strong> • Present Price <strong>₹{present_price_in:.2f}L</strong> • <strong>{kms_in:,} km</strong> • {fuel_in}, {trans_in}, {sell_in}.
            </div>
            """,
            unsafe_allow_html=True,
        )


# --- LAYER 2: MODEL EVALUATION ---
with tab2:
    st.markdown(
        """
        <div class="layer-strip">
            <strong>Layer 2 — Regression Model Evaluation:</strong> Compare R², MAE, and RMSE across trained models and inspect prediction accuracy.
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("R² Score", f"{active_metrics['R2 Score']:.4f}")
    k2.metric("MAE", f"₹ {active_metrics['MAE']:.3f} L")
    k3.metric("RMSE", f"₹ {active_metrics['RMSE']:.3f} L")

    bench_df = pd.DataFrame(
        [
            {"Model": m, "R2 Score": v["R2 Score"], "MAE": v["MAE"], "RMSE": v["RMSE"]}
            for m, v in metrics.items()
        ]
    ).sort_values("R2 Score", ascending=False)
    st.dataframe(bench_df, use_container_width=True, hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        ap_df = pd.DataFrame(
            {"Actual Price": active_metrics["y_test"], "Predicted Price": active_metrics["y_pred"]}
        )
        fig_ap = px.scatter(
            ap_df,
            x="Actual Price",
            y="Predicted Price",
            title=f"Actual vs. Predicted Price ({selected_model})",
            labels={"Actual Price": "Actual Selling Price (Lakhs)", "Predicted Price": "Predicted Price (Lakhs)"},
        )
        max_axis = max(ap_df["Actual Price"].max(), ap_df["Predicted Price"].max())
        fig_ap.add_trace(
            go.Scatter(
                x=[0, max_axis],
                y=[0, max_axis],
                mode="lines",
                name="Ideal Fit",
                line=dict(color="#38bdf8", dash="dash"),
            )
        )
        fig_ap.update_layout(template="plotly_dark", height=390)
        st.plotly_chart(fig_ap, use_container_width=True)

    with c_right:
        residuals = active_metrics["y_test"] - active_metrics["y_pred"]
        fig_res, ax = plt.subplots(figsize=(6.4, 4.2))
        fig_res.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#111827")
        ax.hist(residuals, bins=20, color="#38bdf8", edgecolor="#0f172a", alpha=0.9)
        ax.axvline(0, color="#f43f5e", linestyle="--", linewidth=1.5, label="Zero Error")
        ax.set_title("Residuals Distribution (Matplotlib)", color="#f8fafc", fontsize=11)
        ax.set_xlabel("Actual - Predicted (Lakhs)", color="#cbd5e1")
        ax.set_ylabel("Count", color="#cbd5e1")
        ax.tick_params(colors="#94a3b8")
        ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        st.pyplot(fig_res)


# --- LAYER 3: PREPROCESSING & FEATURE ENGINEERING ---
with tab3:
    st.markdown(
        """
        <div class="layer-strip">
            <strong>Layer 3 — Data Preprocessing & Feature Engineering:</strong> View engineered features, model feature importance, and cleaned dataset rows.
        </div>
        """,
        unsafe_allow_html=True,
    )

    p1, p2 = st.columns([1.25, 1.0])
    with p1:
        st.subheader("Engineered Dataset Preview")
        st.dataframe(df.head(20), use_container_width=True)
    with p2:
        st.subheader("Engineered Features")
        st.markdown(
            """
            <div class="info-panel">
                <h4>Domain Features Created</h4>
                <ul>
                    <li><strong>Car_Age:</strong> Years elapsed since manufacturing year.</li>
                    <li><strong>Kms_Per_Year:</strong> Average annual odometer usage.</li>
                    <li><strong>Model_Goodwill_Index:</strong> Relative price tier index by model.</li>
                    <li><strong>Price_Gap_Lakhs:</strong> Difference between present price and selling price.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    mdl = active_pipe.named_steps["model"]
    prep = active_pipe.named_steps["prep"]
    if hasattr(mdl, "feature_importances_"):
        ohe_cols = list(prep.named_transformers_["cat"].named_steps["ohe"].get_feature_names_out(cat_cols))
        all_names = num_cols + ohe_cols
        imp_df = (
            pd.DataFrame({"Feature": all_names, "Importance": mdl.feature_importances_})
            .sort_values("Importance", ascending=False)
            .head(12)
            .sort_values("Importance", ascending=True)
        )
        fig_fi = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title=f"Top 12 Influential Features ({selected_model})",
            color="Importance",
            color_continuous_scale="Blues",
        )
        fig_fi.update_layout(template="plotly_dark", height=390, showlegend=False)
        st.plotly_chart(fig_fi, use_container_width=True)


# --- LAYER 4: EDA & REAL-WORLD INSIGHTS ---
with tab4:
    st.markdown(
        """
        <div class="layer-strip">
            <strong>Layer 4 — Exploratory Data Analysis & Real-World Applications:</strong> Explore how present price, age, and fuel/transmission affect resale valuation.
        </div>
        """,
        unsafe_allow_html=True,
    )

    e1, e2 = st.columns(2)
    with e1:
        fig_pp = px.scatter(
            df,
            x="Present_Price",
            y="Selling_Price",
            color="Fuel_Type",
            hover_data=["Car_Name", "Year", "Driven_kms"],
            title="Present Price vs. Selling Price by Fuel Type",
            labels={"Present_Price": "Present Price (Lakhs)", "Selling_Price": "Selling Price (Lakhs)"},
        )
        fig_pp.update_layout(template="plotly_dark", height=390)
        st.plotly_chart(fig_pp, use_container_width=True)

    with e2:
        top_models = (
            df.groupby("Car_Name", as_index=False)["Selling_Price"]
            .mean()
            .sort_values("Selling_Price", ascending=False)
            .head(10)
            .sort_values("Selling_Price", ascending=True)
        )
        fig_tm = px.bar(
            top_models,
            x="Selling_Price",
            y="Car_Name",
            orientation="h",
            title="Top 10 Highest Average Selling Price Models",
            labels={"Selling_Price": "Avg Selling Price (Lakhs)", "Car_Name": "Model"},
            color="Selling_Price",
            color_continuous_scale="Tealgrn",
        )
        fig_tm.update_layout(template="plotly_dark", height=390, showlegend=False)
        st.plotly_chart(fig_tm, use_container_width=True)

    st.subheader("Real-World Applications")
    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown(
            """
            <div class="info-panel">
                <h4>1. Used Vehicle Valuation</h4>
                Instant fair-price estimation for buyers and sellers based on model popularity, odometer reading, ownership history, and age.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r2:
        st.markdown(
            """
            <div class="info-panel">
                <h4>2. Auto Insurance & Financing</h4>
                Supports depreciation modeling for insurance coverage valuation and vehicle loan risk assessment.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r3:
        st.markdown(
            """
            <div class="info-panel">
                <h4>3. Dealer Inventory Pricing</h4>
                Helps dealerships price stock competitively across Petrol, Diesel, CNG, Manual, and Automatic variants.
            </div>
            """,
            unsafe_allow_html=True,
        )