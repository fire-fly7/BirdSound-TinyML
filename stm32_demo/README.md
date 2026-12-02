# Bird GIF replay demo

Flashed on cy_linux, project /home/cy/code/program/LED_TEST, build/gif-replay.
This is a fixed replay of the supplied GIF, not live inference.

Seven examples, eight 1-second slices each. UART returns slice top-1 and displayed integer confidence; final messages return the eight displayed mean probabilities and card score. Intermediate eight-class means are not included. Rounded values are preserved, not renormalized.
Example 6 retains the GIF discrepancy: card 42.4%, Yellow Warbler bar 42.2%.

LED sequence: all off=READY; blue=processing each slice; green=final correct (examples 1-5); red=final misclassified (examples 6-7). A final result is held for 3 seconds. Playback repeats.

UART: 115200 8N1, no flow control. COM1 LPUART1 TX PG7/RX PG8; COM2 USART3 TX PD8/RX PD9. Both transmit the same messages. Linux VCP: /dev/ttyACM0. Flash verified; USB VCP data has not been received, so serial presentation remains unverified. LED optical state was not visually observed remotely.

Read server output:
python3 /home/cy/code/program/LED_TEST/build/gif-replay/monitor.py --seconds 100

Restore original flash (server project directory):
openocd -f flash.cfg -c "program build/gif-replay/backup/pre-demo-flash.bin 0x08000000 verify reset exit"

Original full Flash backup: 524288 bytes; SHA256 f96dd35b08709a80df2e941fccf133e3ee443a2094e711d836ea72535421555c.
Local gif_replay.hex matches the flashed demo. sim_demo.c contains replay data; reference/ contains extracted GIF frames.
