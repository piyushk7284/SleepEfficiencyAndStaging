import pandas as pd

import skdh

def read_data(file_path):
    """
    Read the sleep stage data from a CSV file.

    Parameters:
        file_path (str): Path to the input CSV file.

    Returns:
        pd.DataFrame: DataFrame containing the sleep stage data.
    """
    df = pd.read_csv(file_path)
    return df

def get_skdh_csv_reader():
    """
    """
    column_names = {
        'accel': ['ACC_X', 'ACC_Y', 'ACC_Z'],
        'temperature': ['TEMP']
    }
    raw_conversions = {
        'accel': 64,
        'temperature': 1
    }

    return skdh.io.ReadCSV(
        time_col_name='TIMESTAMP',
        column_names=column_names,
        drop_duplicate_timestamps=True,
        fill_gaps=False,
        to_datetime_kwargs={
            'unit': 's',
        },
        raw_conversions=raw_conversions
    )

def get_preparation_end_idx(sample_df):
    """ Get the end index of the preparation phase from the sample DataFrame."""
    return sample_df[sample_df['Sleep_Stage'] == 'P'].index[-1]

def get_preparation_end_time(sample_df):
    """ Get the end time of the preparation phase from the sample DataFrame."""
    return sample_df['TIMESTAMP'].iloc[get_preparation_end_idx(sample_df)]

def dump_data_for_asleep(df, file_path):
    """
    Dump the DataFrame in the format required by the asleep tool.

    Parameters:
        df (pd.DataFrame): DataFrame containing sleep stage data.
        file_path (str): Path to the output file.
    """
    columns_to_dump = ['time', 'x', 'y', 'z']
    column_mapping = {
        'TIMESTAMP': 'time',
        'ACC_X': 'x',
        'ACC_Y': 'y',
        'ACC_Z': 'z'
    }
    df = df.rename(columns=column_mapping)[columns_to_dump]
    df.to_csv(file_path, index=False)