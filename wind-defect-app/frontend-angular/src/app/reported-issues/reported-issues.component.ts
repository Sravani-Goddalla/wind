import { Component, OnInit } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';

@Component({
  selector: 'app-reported-issues',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './reported-issues.component.html',
  styleUrls: ['./reported-issues.component.scss']
})
export class ReportedIssuesComponent implements OnInit {
  reports: any[] = [];
  hasReports = false;

  constructor(private http: HttpClient) {}

  ngOnInit(): void {
    this.loadReports();
  }

  loadReports() {
    this.http.get<any[]>('http://localhost:5000/get_reports').subscribe({
      next: (data) => {
        this.reports = data;
        this.hasReports = data.length > 0;
      },
      error: (err) => console.error('Error loading reports:', err)
    });
  }

  restoreIssue(sessionId: string) {
    const formData = new FormData();
    formData.append('session_id', sessionId);

    this.http.post('http://localhost:5000/restore_issue', formData).subscribe({
      next: () => {
        alert(`✅ Issue ${sessionId} restored successfully.`);
        this.loadReports();
      },
      error: (err) => console.error('Error restoring issue:', err)
    });
  }

  deleteIssue(sessionId: string) {
    if (!confirm(`⚠️ Are you sure you want to permanently delete issue ${sessionId}?`)) {
      return;
    }

    const formData = new FormData();
    formData.append('session_id', sessionId);

    this.http.post('http://localhost:5000/delete_issue', formData).subscribe({
      next: (res: any) => {
        alert(res.message || `🗑️ Issue ${sessionId} deleted successfully.`);
        this.loadReports();
      },
      error: (err) => {
        console.error('Error deleting issue:', err);
        alert('❌ Failed to delete issue.');
      }
    });
  }

  getImageUrl(relPath: string): string {
    return relPath ? `http://localhost:5000/${relPath.replace(/\\/g, '/')}` : '';
  }
}
