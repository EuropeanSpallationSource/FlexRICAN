import time as tm
import pulp
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def make_scenario_figure( country_1_df, country_2_df, scenarios, title, y_title,nrows,scale=1, layout = {},
                           shared_yaxes=True,  height=None, column_titles=["FR", "CZ"], n_cols = 2):
    """
    Create a FR/CZ scenario subplot figure.

    Parameters
    ----------
    scenarios : list of tuples
        Each tuple is:
        (row_title, france_column, czech_column, color)

    scale : float
        Divisor applied to the data, e.g. 1000 or 1e6.
    """

    if type(layout) is int:
        layout = get_layout(layout)

    elif type(layout) is not dict:
        pass

    figure = make_subplots( rows=nrows, cols=n_cols, shared_xaxes=True, shared_yaxes = shared_yaxes , column_titles = column_titles,
                                   row_titles=[s[0] for s in scenarios], vertical_spacing=0.05,  horizontal_spacing=0.055, 
                                     y_title=y_title,  )

    x_1 = country_1_df.index
    x_2 = country_2_df.index

    for row, (name, fr_col, cz_col, color) in enumerate(scenarios, start=1):
        if n_cols== 2:
            figure.add_trace( 
                        go.Scatter( x=x_1, y=country_1_df[fr_col] / scale, mode="lines", name=name,  line={"color": color}, ),
                        row=row,
                        col=1,
                         )
        
            figure.add_trace(
                            go.Scatter(x=x_2, y=country_2_df[cz_col] / scale, mode="lines", name=f"{name} [CZ]", line={"color": color}, showlegend=False, ),
                            row=row,
                            col=2,
                        )
        elif n_cols == 1  :
            if row == 1 : 
                figure.add_trace( 
                                        go.Scatter( x=x_1, y=country_1_df[fr_col] / scale, mode="lines", name=name,  line={"color": color}, showlegend=False,),
                                        row=row,
                                        col=1,
                                        )
            elif row == 2 : 
                figure.add_trace(
                                            go.Scatter(x=x_2, y=country_2_df[cz_col] / scale, mode="lines", name=f"{name} [CZ]", line={"color": color}, showlegend=False, ),
                                            row=row,
                                            col=1,
                                        )
            # break

    figure.update_layout(layout,  title={ "text": title,
                                            "x": 0.7,
                                            "y": 0.99,
                                            "xanchor": "center",
                                            "font": {"color": "black"},
                                        },
                        height=height,
                    )

    figure.layout.title["font"] = {"color": "black"}
    figure.layout.title["xanchor"] = "right"

    for annot in figure.layout["annotations"]:
        annot["font"]["size"] = 32
        annot["font"]["color"] = "black"

    return figure


def make_heat_comparison_figure(
    country_1_df,
    country_2_df,
    rows,
    title="",
    y_title="Power [MW]",
    scale=1,
    layout=2,
    shared_yaxes=True,
    height=1000,
    width=1800,
    column_titles=["FR", "CZ"],
):
    """
    Create a 2-column (FR / CZ) multi-row subplot figure where each subplot
    overlays multiple series (e.g., Heat pump, District Heat, CNRS Heat Demand)
    for OPHR and SSOPHR.

    Parameters
    ----------
    rows : list of tuples
        Each tuple is (row_title, traces), where traces is a list of
        (trace_name, fr_col, cz_col, color, dash).
    """
    if type(layout) is int:
        layout = get_layout(layout)

    figure = make_subplots(
        rows=len(rows),
        cols=2,
        shared_xaxes=True,
        shared_yaxes=shared_yaxes,
        column_titles=column_titles,
        row_titles=[r[0] for r in rows],
        vertical_spacing=0.06,
        horizontal_spacing=0.055,
        y_title=y_title,
    )

    x_1 = country_1_df.index
    x_2 = country_2_df.index

    for row_idx, (row_title, traces) in enumerate(rows, start=1):
        for trace_name, fr_col, cz_col, color, dash in traces:
            show_leg = row_idx == 1
            if fr_col in country_1_df.columns:
                figure.add_trace(
                    go.Scatter(
                        x=x_1,
                        y=country_1_df[fr_col] / scale,
                        mode="lines",
                        name=trace_name,
                        legendgroup=trace_name,
                        showlegend=show_leg,
                        line={"color": color, "dash": dash},
                    ),
                    row=row_idx,
                    col=1,
                )
            if cz_col in country_2_df.columns:
                figure.add_trace(
                    go.Scatter(
                        x=x_2,
                        y=country_2_df[cz_col] / scale,
                        mode="lines",
                        name=trace_name,
                        legendgroup=trace_name,
                        showlegend=False,
                        line={"color": color, "dash": dash},
                    ),
                    row=row_idx,
                    col=2,
                )

    figure.update_layout(
        layout,
        title={
            "text": title,
            "x": 0.5,
            "y": 0.99,
            "xanchor": "center",
            "font": {"color": "black"},
        },
        width=width,
        height=height,
    )

    for annot in figure.layout["annotations"]:
        annot["font"]["size"] = 32
        annot["font"]["color"] = "black"

    return figure



def get_lp_stats(model, solve_time=None):
    variables = model.variables()

    n_true_binary = 0     
    n_binary_like = 0     
    n_integer_other = 0   
    n_continuous = 0

    for v in variables:
        if v.cat == pulp.LpBinary:
            n_true_binary += 1
        elif v.cat == pulp.LpInteger:
            if v.lowBound == 0 and v.upBound == 1:
                n_binary_like += 1
            else:
                n_integer_other += 1
        else:  
            n_continuous += 1

    stats = {
        "n_variables_total": len(variables),
        "n_binary": n_true_binary + n_binary_like,
        "n_binary_declared": n_true_binary,
        "n_binary_by_bounds": n_binary_like,
        "n_integer_general": n_integer_other,
        "n_continuous": n_continuous,
        "n_constraints": len(model.constraints),
        "status": pulp.LpStatus[model.status],
        "solve_time_s": solve_time,
    }
    return stats


def post_processing(df:pd.DataFrame = pd.DataFrame()):
    df["electric_emissions_ref"] = df[["Electricity_Consumption[MW]" , "Taux de Co2"]].product(axis= 1) * 1000

    df["thermal_emissions_ref"] = df[["Heat_demand[MW]" , "cciag_co2"]].product(axis= 1) * 1000

    df["Reference_emissions"] = df[["electric_emissions_ref", "thermal_emissions_ref"]].sum(axis = 1)

    df["Electricity_Consumption[kW]"] = df["Electricity_Consumption[MW]"] * 1000
    try:
        df["heatpump_thermal_Power_S3_MW"] = df["heatpump_thermal_Power_S3_KW"] / 1e3
    except KeyError:
        pass
    try:
        df["heatpump_thermal_Power_S4_MW"] = df["heatpump_thermal_Power_S4_KW"] / 1e3
    except KeyError:
        pass

    return  df

def get_layout(type: int = 1):
    if type == 1:
        layout = {"height" : 900, "width": 1400, "template" : "plotly_white",
                    "title" : "",
                    "font":{"size" : 28},

                'xaxis1': {
                    'zerolinewidth': 2,
                    'zerolinecolor': 'black',
                    'showticklabels': True,
                    "tickangle": -45,  
                    'showline': True, 
                    "title": "Date",
                    'linewidth': 2,  
                    'linecolor': 'black',  
                    'mirror': True  # This creates the frame by mirroring the axis line
                },
                "yaxis1": {
                    "side": 'left',
                    "range": [0, 24],
                    "dtick": 4,
                    'showline': True,
                    'linewidth': 2,
                    'linecolor': 'black',
                    'mirror': True
                },
            
                    "legend" : {"tracegroupgap":8 ,"font_size": 28, "orientation":"h", "yanchor":"bottom","xanchor":"center",
                                "y":-0.152,"x":0.5, "title" : "","itemwidth" : 60
                                },
                                
                                "showlegend": False

                    }


    else:
        layout = {"height" : 1800, "width": 2000, "template" : "plotly_white",
        "font":{"size" : 22},

        "legend" : {"tracegroupgap":8 ,"font_size": 28, "orientation":"h", "yanchor":"bottom","xanchor":"center",
                    "y":-0.12,"x":0.5, "title" : "","itemwidth" : 60
                    },
                    
                    "showlegend": True

        }

        for i in range (1,18):
            layout[f"xaxis{i}"] = { 'showline': True, "tickangle": -45,'showgrid': True,'gridcolor': 'lightgrey',
                'gridwidth': 1, 'linewidth': 2,  'linecolor': 'black',  'mirror': True}
            layout[f"yaxis{i}"] = {'zerolinewidth': 1,'zerolinecolor': 'black', 'showline': True,
                                'showgrid': True,'gridcolor': 'lightgrey','gridwidth': 1, 
                                'linewidth': 2,  'linecolor': 'black',  'mirror': True}

    return layout



def summary(country_1 :str =  "France" , country_1_df = None ,  country_2:str = "Czech Republic" , country_2_df = None):
    c1_name = country_1.split(" ")[0]
    c2_name = country_2.split(" ")[0]
    country_1 = f"{country_1} [t CO2_eqv]"
    country_2 = f"{country_2} [t CO2_eqv]"
    n_days_1 = len(country_1_df.resample("1D").mean())
    n_days_2 = len(country_2_df.resample("1D").mean())

    lca_years_storage = 30
    gwp = (2204/1350) * 1000  # gco2/kwh
    gwp_storage_1 = (gwp / lca_years_storage) * (n_days_1 / 365) / 1e6  # tCO2/kWh
    gwp_storage_2 = (gwp / lca_years_storage) * (n_days_2 / 365) / 1e6  # tCO2/kWh

    lca_years_pv = 25
    gwp_pv_1 = (1e6 / lca_years_pv) * (n_days_1 / 365) / 1e6  # tCO2/kWp
    gwp_pv_2 = (1e6 / lca_years_pv) * (n_days_2 / 365) / 1e6  # tCO2/kWp

    # Exclude per-kWh PV operational CO2 if present in older CSVs so we consistently use kWp-based PV GWP
    for df_c in (country_1_df, country_2_df):
        if "estimated_CO2_S1_pv" in df_c.columns and "estimated_CO2_S1_elec" in df_c.columns:
            df_c["estimated_CO2_S1_total"] = df_c[["estimated_CO2_S1_elec", "estimated_CO2_district_heating"]].sum(axis=1)
        if "estimated_CO2_S2_pv" in df_c.columns and "estimated_CO2_S2_elec" in df_c.columns:
            df_c["estimated_CO2_S2_total"] = df_c[["estimated_CO2_S2_elec", "estimated_CO2_district_heating"]].sum(axis=1)
        if "estimated_CO2_S4_pv" in df_c.columns and "estimated_CO2_S4_elec" in df_c.columns:
            df_c["estimated_CO2_S4_total"] = df_c[["estimated_CO2_S4_elec", "estimated_CO2_S4_district_heat", "estimated_CO2_S4_buffer"]].sum(axis=1)

    scenario_cols = [
        ("SS", "estimated_CO2_S1_total"),
        ("SSOP", "estimated_CO2_S2_total"),
        ("OPHR", "estimated_CO2_S3_total"),
        ("SSOPHR", "estimated_CO2_S4_total"),
        ("Reference", "Reference_emissions"),
    ]

    def _safe_sum_t(df_c, col):
        return (df_c[col].sum() / 1e6) if col in df_c.columns else None

    def _safe_mean(df_c, col):
        return df_c[col].mean() if col in df_c.columns else None

    table = pd.DataFrame(
        {
            country_1: [_safe_sum_t(country_1_df, col) for _, col in scenario_cols],
            country_2: [_safe_sum_t(country_2_df, col) for _, col in scenario_cols],
        },
        index=[label for label, _ in scenario_cols],
    )

    for df_c, col_label, gwp_pv, gwp_stor in (
        (country_1_df, country_1, gwp_pv_1, gwp_storage_1),
        (country_2_df, country_2, gwp_pv_2, gwp_storage_2),
    ):
        pv_s1 = _safe_mean(df_c, "PV_Cap_S1_KWp")
        if pd.notna(table.loc["SS", col_label]) and pv_s1 is not None:
            table.loc["SS", col_label] += pv_s1 * gwp_pv

        pv_s2 = _safe_mean(df_c, "PV_Cap_S2_KWp")
        if pd.notna(table.loc["SSOP", col_label]) and pv_s2 is not None:
            table.loc["SSOP", col_label] += pv_s2 * gwp_pv

        buf_s3 = _safe_mean(df_c, "Buffer_Cap_S3_KWp")
        hp_s3 = _safe_sum_t(df_c, "estimated_CO2_S3_heatpump")
        if pd.notna(table.loc["OPHR", col_label]) and buf_s3 is not None:
            table.loc["OPHR", col_label] += (buf_s3 * gwp_stor) + (hp_s3 or 0.0)

        pv_s4 = _safe_mean(df_c, "PV_Cap_S4_KWp")
        buf_s4 = _safe_mean(df_c, "Buffer_Cap_S4_KWp")
        hp_s4 = _safe_sum_t(df_c, "estimated_CO2_S4_heatpump")
        if pd.notna(table.loc["SSOPHR", col_label]) and pv_s4 is not None and buf_s4 is not None:
            table.loc["SSOPHR", col_label] += (pv_s4 * gwp_pv) + (buf_s4 * gwp_stor) + (hp_s4 or 0.0)

    table[f"{c1_name}_gain[%]"] = (1 - table[country_1] / table.loc["Reference", country_1]) * 100
    table[f"{c2_name}_gain[%]"] = (1 - table[country_2] / table.loc["Reference", country_2]) * 100

    for df_c, cname in ((country_1_df, c1_name), (country_2_df, c2_name)):
        pv_col = f"{cname}_PV_Capacity[MWp]"
        buf_col = f"{cname}_Buffer_Capacity[MWh]"
        table[pv_col] = None
        table[buf_col] = None

        for label, src_col in (("SS", "PV_Cap_S1_KWp"), ("SSOP", "PV_Cap_S2_KWp"), ("SSOPHR", "PV_Cap_S4_KWp")):
            val = _safe_mean(df_c, src_col)
            table.loc[label, pv_col] = (val / 1e3) if val is not None else None

        for label, src_col in (("OPHR", "Buffer_Cap_S3_KWp"), ("SSOPHR", "Buffer_Cap_S4_KWp")):
            val = _safe_mean(df_c, src_col)
            table.loc[label, buf_col] = (val / 1e3) if val is not None else None

    return table.apply(pd.to_numeric, errors="coerce").round(3)
    
