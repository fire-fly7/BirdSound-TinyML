from pathlib import Path
import sys
root=Path('/home/cy/code/program/LED_TEST')
p=root/'CMakeLists.txt'
s=p.read_text()
marker='elseif(STM32_DEPLOY_APP STREQUAL "microphone_test")'
addition='''elseif(STM32_DEPLOY_APP STREQUAL "simulation_demo")
    set(STM32_DEPLOY_APP_DEFINITIONS STM32_DEPLOY_SIMULATION_DEMO=1)
    set(STM32_DEPLOY_APP_SOURCES App/Demo/sim_demo.c)
'''
if 'STREQUAL "simulation_demo"' not in s:
    assert marker in s
    p.write_text(s.replace(marker,addition+marker,1))
dest=root/'App/Demo/sim_demo.c'
dest.parent.mkdir(parents=True,exist_ok=True)
dest.write_text(sys.stdin.read())
print(dest)
