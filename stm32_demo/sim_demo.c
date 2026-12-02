#include "stm32_deploy_app.h"
#include "stm32l5xx_nucleo.h"
#include <stdio.h>
#include <string.h>

/* Scripted presentation data only: no microphone, feature extraction or model. */
static const char *names[8] = {"Red-winged Blackbird", "Northern Cardinal", "Brown Creeper", "American Crow", "Yellow Warbler", "American Redstart", "American Goldfinch", "American Robin"};
static const unsigned truth[7] = {0,1,3,4,5,6,7};
static const unsigned winners[7][8] = {
 {1,0,4,0,5,0,0,4}, {1,1,3,4,5,5,3,3},
 {1,1,1,3,3,3,7,1}, {4,4,4,4,4,4,4,0},
 {3,3,5,4,5,5,3,4}, {4,5,3,1,1,4,4,4},
 {5,3,3,5,0,7,1,1}};
static const unsigned confidence[7][8] = {
 {46,99,42,97,38,86,100,48}, {99,89,39,38,39,33,81,52},
 {19,28,40,89,48,47,47,37}, {94,98,59,75,55,98,91,88},
 {45,52,42,38,41,49,29,42}, {91,24,23,21,73,46,76,89},
 {59,34,34,33,23,38,79,55}};
/* Tenths of a percent, transcribed from final GIF bars; do not renormalize. */
static const unsigned final_prob[7][8] = {
 {581,70,5,16,160,128,7,32}, {51,339,36,239,123,161,20,31},
 {58,190,65,319,63,75,92,144}, {135,13,4,9,713,74,48,3},
 {83,57,21,236,246,345,7,6}, {40,179,46,66,422,183,32,32},
 {66,292,39,117,145,225,40,77}};
static const unsigned card_score[7] = {581,339,319,713,345,424,292};
static void send_line(const char *s) {
 (void)HAL_UART_Transmit(&hcom_uart[COM2], (uint8_t *)s, (uint16_t)strlen(s), 500);
 if (HAL_UART_Transmit(&hcom_uart[COM1], (uint8_t *)s, (uint16_t)strlen(s), 500) != HAL_OK) BSP_LED_On(LED_RED);
}
static unsigned top(const unsigned *a) { unsigned k=0; for(unsigned j=1;j<8;j++) if(a[j]>a[k]) k=j; return k; }
static void report(unsigned example, unsigned slice, int final) {
 char b[1024]; unsigned k=top(final_prob[example]);
 int n=snprintf(b,sizeof(b),"{\"mode\":\"GIF_REPLAY\",\"example\":%u,\"examples\":7,\"slice\":%u,\"slices\":8,\"state\":\"%s\",\"truth\":\"%s\",\"slice_top1\":\"%s\",\"slice_confidence_pct\":%u",example+1,slice,final?(k==truth[example]?"CORRECT":"MISCLASSIFIED"):"LISTENING",names[truth[example]],names[winners[example][slice-1]],confidence[example][slice-1]);
 if(final) {
  n+=snprintf(b+n,sizeof(b)-(unsigned)n,",\"prediction\":\"%s\",\"card_confidence_pct\":%u.%u,\"mean_probabilities_pct\":[",names[k],card_score[example]/10,card_score[example]%10);
  for(unsigned j=0;j<8;j++) n+=snprintf(b+n,sizeof(b)-(unsigned)n,"%s%u.%u",j?",":"",final_prob[example][j]/10,final_prob[example][j]%10);
  n+=snprintf(b+n,sizeof(b)-(unsigned)n,"]");
 }
 snprintf(b+n,sizeof(b)-(unsigned)n,"}\r\n"); send_line(b);
}
int STM32DeployApp_Run(void) {
 COM_InitTypeDef c={.BaudRate=115200,.WordLength=COM_WORDLENGTH_8B,.StopBits=COM_STOPBITS_1,.Parity=COM_PARITY_NONE,.HwFlowCtl=COM_HWCONTROL_NONE};
 BSP_LED_Init(LED_GREEN); BSP_LED_Init(LED_BLUE); BSP_LED_Init(LED_RED);
 if(BSP_COM_Init(COM1,&c)!=BSP_ERROR_NONE) return -1;
 if(BSP_COM_Init(COM2,&c)!=BSP_ERROR_NONE) return -1;
 for(;;) {
  send_line("\r\nGIF REPLAY | Values transcribed from reference animation | No live inference\r\n");
  send_line("PIPELINE (illustration): 16kHz -> 1s slices -> Log-Mel 40x32 -> INT8 DS-CNN -> softmax x8 -> mean over slices\r\n");
  send_line("LABELS: RWBL,NOCA,BRCR,AMCR,YEWA,AMRE,AMGO,AMRO | probabilities: percent, as displayed in GIF\r\n");
  for(unsigned e=0;e<7;e++) {
   BSP_LED_Off(LED_GREEN); BSP_LED_Off(LED_RED); BSP_LED_Off(LED_BLUE);
   char b[256]; snprintf(b,sizeof(b),"{\"mode\":\"GIF_REPLAY\",\"example\":%u,\"state\":\"READY\",\"truth\":\"%s\"}\r\n",e+1,names[truth[e]]); send_line(b); HAL_Delay(1200);
   for(unsigned s=0;s<8;s++) {
    BSP_LED_On(LED_BLUE); HAL_Delay(850);
    report(e,s+1,0); BSP_LED_Off(LED_BLUE); HAL_Delay(150);
    if(s==7) { unsigned k=top(final_prob[e]); BSP_LED_On(k==truth[e]?LED_GREEN:LED_RED); report(e,8,1); }
   }
   HAL_Delay(3000);
  }
  send_line("GIF REPLAY cycle complete; restarting in 3 seconds.\r\n"); HAL_Delay(3000);
 }
}
