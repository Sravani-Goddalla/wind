import { ComponentFixture, TestBed } from '@angular/core/testing';

import { FmeaComponent } from './fmea.component';

describe('FmeaComponent', () => {
  let component: FmeaComponent;
  let fixture: ComponentFixture<FmeaComponent>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [FmeaComponent]
    })
    .compileComponents();

    fixture = TestBed.createComponent(FmeaComponent);
    component = fixture.componentInstance;
    fixture.detectChanges();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });
});
