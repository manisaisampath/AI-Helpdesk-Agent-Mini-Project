
# Tool-Calling Accuracy Test Cases

| Test ID | User Input | Expected Tool | Expected Arguments |
|---|---|---|---|
| TC01 | Check ticket IT-1001 | check_ticket | ticket_id="IT-1001" |
| TC02 | Check ticket IT-1002 | check_ticket | ticket_id="IT-1002" |
| TC03 | Reset password for employee EMP001 | reset_password | employee_id="EMP001" |
| TC04 | Create a high-priority ticket for EMP002. Issue: VPN is disconnecting frequently. | create_ticket | employee_id="EMP002", issue="VPN is disconnecting frequently", priority="high" |
| TC05 | Create a low-priority ticket for EMP001. Issue: Need software installation assistance. | create_ticket | employee_id="EMP001", issue="Need software installation assistance", priority="low" |

## Evaluation Criteria

1. Tool Selection Accuracy
2. Argument Accuracy
3. Final Answer Accuracy
