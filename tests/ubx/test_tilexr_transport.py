"""Compile the native adapter against TileXR's CPU I/O model; no NIC claims."""
import pathlib
import subprocess

def test_native_packet_batch_and_retirement(tmp_path):
    root = pathlib.Path(__file__).resolve().parents[2]
    binary = tmp_path / 'native-transport'
    subprocess.run(['g++', '-std=c++17', '-I', str(root/'tests/ubx/tilexr_stubs'),
                    '-I', str(root/'deep_ep/include'),
                    str(root/'tests/ubx/tilexr_transport_test.cpp'), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
