import io
import json
import logging
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from .atomic_io import write_file_atomic, write_json_atomic

_logger = logging.getLogger(__name__)


def write_QuickNII_XML(df: pd.DataFrame, filename: str, aligner: str) -> None:
    """
    Converts a pandas DataFrame to a quickNII compatible XML
    """
    df_temp = df.copy()
    # Image size is optional metadata; a frame without it must still export.
    for size_column in ("height", "width"):
        if size_column not in df_temp.columns:
            df_temp[size_column] = np.nan
    if "nr" not in df_temp.columns:
        df_temp["nr"] = np.arange(len(df_temp)) + 1
    df_aligned = df_temp[
        ["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz"]
    ].notna().all(axis=1)
    df_temp[["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz", "nr"]] = df_temp[
        ["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz", "nr"]
    ].astype(str)
    out_df = pd.DataFrame(
        {
            "anchoring": "ox="
            + (df_temp.ox)
            + "&oy="
            + (df_temp.oy)
            + "&oz="
            + (df_temp.oz)
            + "&ux="
            + (df_temp.ux)
            + "&uy="
            + (df_temp.uy)
            + "&uz="
            + (df_temp.uz)
            + "&vx="
            + (df_temp.vx)
            + "&vy="
            + (df_temp.vy)
            + "&vz="
            + (df_temp.vz),
            "filename": df_temp.Filenames,
            "height": df_temp.height,
            "width": df_temp.width,
            "nr": df_temp.nr,
        }
    )
    _logger.info("Saving QuickNII XML to %s.xml", filename)

    first_nr = str(out_df["nr"].iloc[0]) if len(out_df) else ""
    last_nr = str(out_df["nr"].iloc[-1]) if len(out_df) else ""

    root = ET.Element(
        "series",
        attrib={
            "first": first_nr,
            "last": last_nr,
            "name": str(filename),
            "aligner": str(aligner),
        },
    )

    for row, aligned in zip(out_df.itertuples(index=False), df_aligned.to_numpy()):
        attrib = {}
        # An unaligned section has NaN anchoring; writing "ox=nan&..." produces
        # a file QuickNII cannot use. Omit the attribute, as QuickNII does.
        if aligned:
            attrib["anchoring"] = str(row.anchoring)
        attrib["filename"] = str(row.filename)
        for key in ("height", "width"):
            if not pd.isna(getattr(row, key)):
                attrib[key] = str(getattr(row, key))
        attrib["nr"] = str(row.nr)
        ET.SubElement(root, "slice", attrib=attrib)

    tree = ET.ElementTree(root)
    write_file_atomic(
        filename + ".xml",
        lambda tmp: tree.write(tmp, encoding="utf-8", xml_declaration=True),
    )



def read_QuickNII_XML(filename: str) -> pd.DataFrame:
    """
    Converts a QuickNII XML to a pandas dataframe
    """
    # read raw XML and escape bare & characters found in anchoring attrs
    with open(filename, "r", encoding="utf-8") as f:
        raw = f.read()
    # only replace & that are not pre-escaped entities
    raw = re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;)", "&amp;", raw)
    # parse from cleaned string
    try:
        df = pd.read_xml(io.StringIO(raw), parser="etree")
    except ValueError:
        # A series with no <slice> children has no nodes for pandas to parse.
        if "<slice" in raw:
            raise
        df = pd.DataFrame({"filename": []})

    if "anchoring" not in df.columns:
        if "filename" not in df.columns:
            raise ValueError("Invalid QuickNII XML: missing 'anchoring' field")
        # Every section unaligned: no slice carries an anchoring attribute.
        df = df.assign(anchoring="")

    vector_columns = ["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz"]
    parsed_anchoring = []
    for anchoring in df["anchoring"].fillna("").astype(str).values:
        key_values = {}
        for item in anchoring.split("&"):
            if "=" not in item:
                continue
            key, value = item.split("=", 1)
            try:
                key_values[key] = float(value)
            except ValueError:
                key_values[key] = np.nan
        parsed_anchoring.append([key_values.get(column, np.nan) for column in vector_columns])

    out_df = pd.DataFrame({"Filenames": df["filename"]})
    out_df[vector_columns] = np.array(parsed_anchoring, dtype=float).reshape(
        len(df), 9
    )
    for optional_column in ["nr", "height", "width"]:
        if optional_column in df.columns:
            out_df[optional_column] = df[optional_column]
    return out_df



def write_QUINT_JSON(
    df: pd.DataFrame, filename: str, aligner: str, target: str
) -> None:
    """
    Converts a pandas DataFrame to a QUINT (QuickNII, Visualign, & Nutil) compatible JSON
    """
    if "nr" not in df.columns:
        # Work on a copy: adding a fabricated "nr" to the caller's frame would
        # make later index-based spacing believe real section numbers exist.
        df = df.copy()
        df["nr"] = np.arange(len(df)) + 1
    for size_column in ("height", "width"):
        if size_column not in df.columns:
            df = df.copy()
            df[size_column] = np.nan
    alignments = df[["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz"]].values
    if "markers" in df.columns:
        markers = df.markers.values
    else:
        markers = [[] for _ in range(len(df))]

    def serialize_markers(marker_value):
        if marker_value is None:
            return []
        if isinstance(marker_value, np.ndarray):
            return marker_value.tolist()
        if isinstance(marker_value, (list, tuple)):
            return list(marker_value)
        if isinstance(marker_value, float) and np.isnan(marker_value):
            return []
        return marker_value

    def _is_missing(value):
        try:
            return bool(np.any(pd.isna(value)))
        except (TypeError, ValueError):
            return False

    alignment_metadata = []
    for fn, alignment, nr, marker, h, w in zip(
        df.Filenames, alignments, df.nr, markers, df.height, df.width
    ):
        entry = {"filename": fn}
        # An unaligned section has NaN anchoring. ``json`` would write the bare
        # token ``NaN``, which is not valid JSON and breaks strict readers
        # (QuickNII/Nutil); omit the key instead, as read_QUINT_JSON expects.
        if not _is_missing(alignment):
            entry["anchoring"] = [float(a) for a in alignment]
        for key, value in (("height", h), ("width", w)):
            if not _is_missing(value):
                entry[key] = value
        entry["nr"] = nr
        entry["markers"] = serialize_markers(marker)
        alignment_metadata.append(entry)
    QUINT_json = {
        "name": "",
        "target": target,
        "aligner": aligner,
        "slices": alignment_metadata,
    }
    _logger.info("Saving QUINT JSON to %s.json", filename)
    write_json_atomic(filename + ".json", QUINT_json, allow_nan=False)


def _anchoring_or_nan(anchoring) -> list:
    """Nine floats, or nine NaN when the anchoring is null, missing or malformed."""
    if isinstance(anchoring, (list, tuple)) and len(anchoring) == 9:
        try:
            return [float(a) for a in anchoring]
        except (TypeError, ValueError):
            pass
    return 9 * [np.nan]


def read_QUINT_JSON(filename: str) -> pd.DataFrame:
    """
    Converts a QUINT JSON to a pandas dataframe

    :param json: The path to the QUINT JSON
    :type json: str
    :return: A pandas dataframe
    :rtype: pd.DataFrame
    """
    with open(filename, "r") as f:
        data = json.load(f)
    sections = data["slices"]
    target_volume = data["target"]
    alignments = [_anchoring_or_nan(row.get("anchoring")) for row in sections]
    # Image size is optional in the file; NaN (not []) marks it as missing so
    # both writers omit it instead of emitting "height": [] or crashing.
    height = [row["height"] if "height" in row else np.nan for row in sections]
    width = [row["width"] if "width" in row else np.nan for row in sections]
    filenames = [row["filename"] if "filename" in row else [] for row in sections]
    # A missing section number falls back to the 1-based position, not [].
    section_numbers = [
        row["nr"] if "nr" in row else index + 1 for index, row in enumerate(sections)
    ]
    markers = [row["markers"] if "markers" in row else [] for row in sections]
    df = pd.DataFrame({"Filenames": filenames, "nr": section_numbers})
    df[["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz"]] = np.array(
        alignments, dtype=float
    ).reshape(len(sections), 9)
    df["markers"] = markers
    df["height"] = height
    df["width"] = width
    return df, target_volume
