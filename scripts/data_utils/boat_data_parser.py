import argparse
import struct
from pathlib import Path
from typing import Union
import pandas as pd


# h:- signed , H: unsigned
ACC_UNPACK_TYPE = "<I3h"   # timestamp, ax, ay, az
# PPG_UNPACK_TYPE = "<I2H"   # timestamp, ppg value, IR
PPG_UNPACK_TYPE = "<Ii"   # timestamp, ppg value, IR

ACC_COLUMNS = ["time", "x", "y", "z"]
# PPG_COLUMNS = ["time", "ppg", "Ir"]
PPG_COLUMNS = ["time", "ppg"]


# Parser Utility
class SensorBinaryParser:
    """Utility class to parse binary sensor files."""

    @staticmethod
    def _read_binary(path: Union[str, Path]) -> bytes:
        try:
            with open(path, "rb") as f:
                return f.read()
        except FileNotFoundError:
            raise FileNotFoundError(f"File not found: {path}")
        except Exception as e:
            raise RuntimeError(f"Failed to read binary file: {e}")

    @staticmethod
    def _parse(content: bytes, unpack_type: str, columns: list[str]) -> pd.DataFrame:
        try:
            data_iter = struct.iter_unpack(unpack_type, content)
            df = pd.DataFrame(list(data_iter), columns=columns)
            return df
        except struct.error as e:
            raise RuntimeError(f"Unpack failed. Check format string: {e}")

    def parse_acc(self, path: Union[str, Path]) -> pd.DataFrame:
        content = self._read_binary(path)
        df = self._parse(content, ACC_UNPACK_TYPE, ACC_COLUMNS)
        print(f"ACC parsed: {df.shape}")
        return df

    def parse_ppg(self, path: Union[str, Path]) -> pd.DataFrame:
        content = self._read_binary(path)
        df = self._parse(content, PPG_UNPACK_TYPE, PPG_COLUMNS)
        print(f"PPG parsed: {df.shape}")
        return df


# CLI
def main():
    parser = argparse.ArgumentParser(
        description="Binary Sensor Parser (ACC / PPG)"
    )

    parser.add_argument(
        "--acc",
        help="Path to ACC binary file",
        default=None,
    )

    parser.add_argument(
        "--ppg",
        help="Path to PPG binary file",
        default=None,
    )

    parser.add_argument(
        "--outdir",
        default=None,
        help="Optional output directory to save CSVs",
    )

    args = parser.parse_args()

    # validation
    if not args.acc and not args.ppg:
        parser.error("At least one of --acc or --ppg must be provided")

    sensor_parser = SensorBinaryParser()

    try:
        # ACC
        if args.acc:
            acc_df = sensor_parser.parse_acc(args.acc)
            print(acc_df.head())

            if args.outdir:
                acc_input_path = Path(args.acc)
                out_path = Path(args.outdir) / f"{acc_input_path.stem}.csv"
                acc_df.to_csv(out_path, index=False)
                print(f"ACC saved - {out_path}")

        # PPG
        if args.ppg:
            ppg_df = sensor_parser.parse_ppg(args.ppg)
            print(ppg_df.head())

            if args.outdir:
                ppg_input_path = Path(args.ppg)
                out_path = Path(args.outdir) / f"{ppg_input_path.stem}.csv"
                ppg_df.to_csv(out_path, index=False)
                print(f"PPG saved - {out_path}")

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
