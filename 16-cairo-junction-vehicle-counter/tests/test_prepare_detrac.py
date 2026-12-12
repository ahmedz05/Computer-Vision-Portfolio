from pathlib import Path

import pytest

from prepare_detrac import parse_sequence_xml


def test_parse_sequence_preserves_vehicle_boxes_ids_and_sequence_split(tmp_path):
    xml = tmp_path / "MVI_0001.xml"
    xml.write_text("""<sequence name="MVI_0001">
      <frame num="1"><target_list>
        <target id="7"><box left="10" top="20" width="30" height="40"/>
          <attribute vehicle_type="car" truncation_ratio="0.1"/>
        </target>
        <target id="8"><box left="1" top="2" width="3" height="4"/>
          <attribute vehicle_type="bus" truncation_ratio="0"/>
        </target>
      </target_list></frame>
    </sequence>""", encoding="utf-8")
    rows = parse_sequence_xml(xml, "train")
    assert rows[0]["sequence_id"] == "MVI_0001"
    assert rows[0]["split"] == "train"
    assert rows[0]["image"] == "DETRAC-Images/MVI_0001/img00001.jpg"
    assert rows[0]["vehicle_count"] == 2
    assert rows[0]["vehicles"][0]["bbox_xyxy"] == [10.0, 20.0, 40.0, 60.0]
    assert rows[0]["vehicles"][1]["class"] == "bus"


def test_parse_sequence_rejects_unknown_vehicle_type(tmp_path):
    xml = tmp_path / "bad.xml"
    xml.write_text("""<sequence name="bad"><frame num="1"><target_list>
      <target id="1"><box left="0" top="0" width="2" height="2"/>
        <attribute vehicle_type="scooter"/>
      </target></target_list></frame></sequence>""", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown vehicle_type"):
        parse_sequence_xml(xml, "train")
